//! The scores of a text search's matches, added up by row ID.
//!
//! A common word's postings hold hundreds of thousands of documents, so the scores are kept
//! in an array with a slot per row ID. A search with few matches spread over many row IDs
//! sorts them instead. Both add a document's parts in the order of the lists, so the sums
//! are the same to the last bit.

/// Row IDs per posting beyond which sorting beats clearing an array.
const SPREAD: usize = 32;

/// What an array slot holds when its document does not match. Scores are never negative.
const ABSENT: f64 = -1.0;

pub(super) enum Scores {
    /// The first slot's row ID, a slot for it and every later one, and the matches among them.
    Array(i64, Vec<f64>, usize),
    /// Matches in row ID order.
    Sorted(Vec<(i64, f64)>),
}

/// Scores added up a list at a time, for more lists than fit in memory together.
pub(super) struct Sum {
    first: i64,
    slots: Vec<f64>,
    matches: usize,
}

impl Sum {
    /// Room for the row IDs from `first` to `last`.
    pub(super) fn over(first: i64, last: i64) -> Self {
        Self {
            first,
            slots: vec![ABSENT; last.abs_diff(first) as usize + 1],
            matches: 0,
        }
    }

    pub(super) fn add(&mut self, list: &[(i64, f64)], part: impl Fn(f64) -> f64) {
        for (rowid, weight) in list {
            let score = part(*weight);
            let slot = &mut self.slots[(rowid - self.first) as usize];
            if *slot < 0.0 {
                self.matches += 1;
                *slot = score;
            } else {
                *slot += score;
            }
        }
    }

    /// The scores, with a score of 0 for the documents `also` that no list holds.
    pub(super) fn finish(mut self, also: &[i64]) -> Scores {
        for rowid in also {
            let slot = &mut self.slots[(rowid - self.first) as usize];
            if *slot < 0.0 {
                self.matches += 1;
                *slot = 0.0;
            }
        }
        Scores::Array(self.first, self.slots, self.matches)
    }
}

impl Scores {
    /// Add up `lists`, each in row ID order, after giving each entry its score with `part`.
    /// The documents `also` match too, with a score of 0 unless a list holds them.
    pub(super) fn new(
        lists: &[&[(i64, f64)]],
        part: impl Fn(usize, f64) -> f64,
        also: &[i64],
    ) -> Self {
        let ends = lists
            .iter()
            .filter_map(|list| Some((list.first()?.0, list.last()?.0)))
            .chain(also.iter().map(|rowid| (*rowid, *rowid)));
        let Some((first, last)) = ends.reduce(|a, b| (a.0.min(b.0), a.1.max(b.1))) else {
            return Self::Sorted(Vec::new());
        };
        let span = last.abs_diff(first) as usize;
        let postings = lists.iter().map(|list| list.len()).sum::<usize>() + also.len();
        if span / SPREAD > postings {
            let mut parts = Vec::with_capacity(postings);
            for (at, list) in lists.iter().enumerate() {
                parts.extend(
                    list.iter()
                        .map(|(rowid, weight)| (*rowid, part(at, *weight))),
                );
            }
            parts.extend(also.iter().map(|rowid| (*rowid, 0.0)));
            // Stable, so a document's parts stay in list order.
            parts.sort_by_key(|(rowid, _)| *rowid);
            parts.dedup_by(|next, kept| {
                let same = next.0 == kept.0;
                if same {
                    kept.1 += next.1;
                }
                same
            });
            return Self::Sorted(parts);
        }
        let mut sum = Sum::over(first, last);
        for (at, list) in lists.iter().enumerate() {
            sum.add(list, |weight| part(at, weight));
        }
        sum.finish(also)
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Array(_, _, matches) => *matches,
            Self::Sorted(scores) => scores.len(),
        }
    }

    pub(super) fn get(&self, rowid: i64) -> Option<f64> {
        match self {
            Self::Array(first, slots, _) => {
                let at = usize::try_from(rowid.checked_sub(*first)?).ok()?;
                slots.get(at).copied().filter(|score| *score >= 0.0)
            }
            Self::Sorted(scores) => scores
                .binary_search_by_key(&rowid, |(rowid, _)| *rowid)
                .ok()
                .map(|at| scores[at].1),
        }
    }

    /// Call `visit` with every match and its score, in row ID order.
    pub(super) fn each(&self, mut visit: impl FnMut(i64, f64)) {
        match self {
            Self::Array(first, slots, _) => {
                for (rowid, score) in (*first..).zip(slots) {
                    if *score >= 0.0 {
                        visit(rowid, *score);
                    }
                }
            }
            Self::Sorted(scores) => {
                for (rowid, score) in scores {
                    visit(*rowid, *score);
                }
            }
        }
    }

    /// The matches' row IDs, in order.
    pub(super) fn rowids(&self) -> Vec<i64> {
        let mut rowids = Vec::with_capacity(self.len());
        self.each(|rowid, _| rowids.push(rowid));
        rowids
    }

    /// The score of the `nth` best match, counted from 1 and leaving out the row IDs in
    /// `except`, or `None` when there are no more than `nth`.
    pub(super) fn edge(&self, nth: usize, except: &[i64]) -> Option<f64> {
        if nth == 0 {
            return None;
        }
        let keep = |best: &mut Vec<f64>| {
            best.select_nth_unstable_by(nth - 1, |a, b| b.total_cmp(a));
            best.truncate(nth);
            best[nth - 1]
        };
        // The best so far, cut back to `nth` whenever twice as many have gathered.
        let mut best = Vec::new();
        let mut edge = ABSENT;
        let mut seen = 0usize;
        self.each(|rowid, score| {
            if score > edge {
                if except.contains(&rowid) {
                    return;
                }
                best.push(score);
                if best.len() >= nth.saturating_mul(2).saturating_add(256) {
                    edge = keep(&mut best);
                }
            }
            seen += 1;
        });
        (seen > nth).then(|| keep(&mut best))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn arrays_and_sorted_scores_add_up_the_same() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut below = |n: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % n
        };
        let mut kinds = [0; 2];
        for _ in 0..400 {
            let span = [3, 50, 5_000, 1_000_000][below(4) as usize];
            let lists: Vec<Vec<(i64, f64)>> = (0..below(5))
                .map(|_| {
                    (0..below(300))
                        .map(|_| (below(span) as i64 - 20, (below(9) + 1) as f64 * 0.1))
                        .collect::<BTreeMap<_, _>>()
                        .into_iter()
                        .collect()
                })
                .collect();
            let also: Vec<i64> = (0..below(4)).map(|_| below(span) as i64).collect();
            let part = |at: usize, weight: f64| weight / (at as f64 + 1.7);
            let mut expected = BTreeMap::<i64, f64>::new();
            for (at, list) in lists.iter().enumerate() {
                for (rowid, weight) in list {
                    *expected.entry(*rowid).or_default() += part(at, *weight);
                }
            }
            for rowid in &also {
                expected.entry(*rowid).or_default();
            }
            let slices: Vec<&[(i64, f64)]> = lists.iter().map(Vec::as_slice).collect();
            let scores = Scores::new(&slices, part, &also);
            kinds[usize::from(matches!(scores, Scores::Array(..)))] += 1;
            assert_eq!(scores.len(), expected.len());
            let mut all = Vec::new();
            scores.each(|rowid, score| all.push((rowid, score)));
            assert_eq!(all, expected.clone().into_iter().collect::<Vec<_>>());
            assert_eq!(
                scores.rowids(),
                expected.keys().copied().collect::<Vec<_>>()
            );
            for rowid in [-21, -20, 0, 7, span as i64, i64::MIN, i64::MAX] {
                assert_eq!(scores.get(rowid), expected.get(&rowid).copied());
            }
            let except: Vec<i64> = expected.keys().copied().take(below(3) as usize).collect();
            let mut ranked: Vec<f64> = expected
                .iter()
                .filter(|(rowid, _)| !except.contains(rowid))
                .map(|(_, score)| *score)
                .collect();
            ranked.sort_by(|a, b| b.total_cmp(a));
            for nth in [0, 1, 2, 10, 100, ranked.len(), ranked.len() + 1] {
                let edge = (nth > 0 && nth < ranked.len()).then(|| ranked[nth - 1]);
                assert_eq!(scores.edge(nth, &except), edge, "{nth} of {}", ranked.len());
            }
        }
        assert!(kinds.iter().all(|count| *count > 50), "{kinds:?}");
    }
}
