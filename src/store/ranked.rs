//! Text search ranked from the full-text index's word lists instead of from every match.
//!
//! The scan reads and scores every document holding any query word. Here the index first
//! lists, per query word, the readable matches that hold it. That gives each match the set
//! of words it holds, each word's document frequency, and the total, without reading a
//! document. A word adds less than `idf × SATURATION` to a score, so a match scores below
//! the sum of that bound over its words. Matches are read best bound first, and reading
//! stops once the page's last hit scores at least every bound left: the page is the scan's.
//! A question's borrowed words are found and ranked the same way.
//!
//! Document frequencies count the index's tokens, and a word scores only in a document the
//! index lists for it. For text the index and [`crate::terms`] split alike, which is all
//! ASCII text, the scores equal the scan's exactly; the path only takes ASCII query words.
use super::ACCESS;
use super::fields;
use super::listing::Selection;
use super::query::{
    SATURATION, SearchPage, SearchRequest, evidence_terms, exact_identifier, frequency, idf,
    offsets, saturate,
};
use super::{Document, Snapshot};
use anyhow::Result;
use rusqlite::params_from_iter;
use rusqlite::types::Value as Sql;
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Documents read between checks of whether the page is settled.
const BATCH: usize = 128;

/// A match read and scored, with whether its ID or SKU is the search text.
struct Scored {
    document: Document,
    score: f64,
    identifier: bool,
}

/// What ranking knows of the matches without reading them: the words each holds, as bits
/// in the order of `words`, the documents matched by ID or SKU, and each word's weight.
struct Matches {
    words: Vec<String>,
    held: BTreeSet<String>,
    masks: HashMap<i64, u64>,
    identifiers: BTreeMap<i64, Document>,
    weights: Vec<f64>,
}

impl Matches {
    fn new(held: BTreeSet<String>) -> Self {
        Self {
            words: held.iter().cloned().collect(),
            held,
            masks: HashMap::new(),
            identifiers: BTreeMap::new(),
            weights: Vec::new(),
        }
    }

    fn score(&self, document: &Document, mask: u64, boosts: &BTreeMap<String, f64>) -> f64 {
        let counts = frequency(document, &self.held, &[], &[], boosts);
        self.words
            .iter()
            .enumerate()
            .filter(|(bit, _)| mask & (1 << bit) != 0)
            .filter_map(|(bit, word)| Some(self.weights[bit] * saturate(*counts.get(word)?)))
            .sum()
    }

    fn bound(&self, mask: u64) -> f64 {
        (0..self.words.len())
            .filter(|bit| mask & (1 << bit) != 0)
            .map(|bit| self.weights[bit] * SATURATION)
            .sum()
    }

    /// Set each word's weight from how many of `population` documents hold it.
    fn weigh(&mut self, population: usize) {
        let mut frequencies = vec![0; self.words.len()];
        for mask in self.masks.values() {
            for (bit, count) in frequencies.iter_mut().enumerate() {
                *count += usize::from(mask & (1 << bit) != 0);
            }
        }
        self.weights = frequencies.iter().map(|df| idf(population, *df)).collect();
    }

    fn rowids(&self) -> impl Iterator<Item = i64> + '_ {
        self.masks.keys().copied().chain(
            self.identifiers
                .keys()
                .copied()
                .filter(|rowid| !self.masks.contains_key(rowid)),
        )
    }
}

#[cfg(test)]
thread_local! {
    /// Searches this path answered, and how many of them were questions.
    pub(super) static ANSWERED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

fn plain(words: &BTreeSet<String>) -> bool {
    words.iter().all(|w| {
        w.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
    })
}

impl Snapshot {
    /// The page for a relevance-ranked text search, or `None` when it needs the scan. The
    /// caller has ruled out fuzzy matching, prefixes and analyzed fields.
    pub(super) fn ranked(
        &self,
        request: &SearchRequest,
        principals: &[String],
        settings: &Value,
        (words, question): (&BTreeSet<String>, bool),
        boosts: &BTreeMap<String, f64>,
    ) -> Result<Option<SearchPage>> {
        let text = request.text.trim();
        if words.is_empty()
            || words.len() > 64
            || !plain(words)
            || !request.sort.is_empty()
            || request.group.is_some()
            || !request.aggregations.is_empty()
            || !request.facet_filters.is_empty()
            || !request.nested_facets.is_empty()
            || request
                .facets
                .iter()
                .any(|key| fields::facet_table(settings, key).is_none())
            || request
                .filter
                .as_ref()
                .is_some_and(|f| !fields::exact(f, settings))
            || text.starts_with(['[', '{'])
        {
            return Ok(None);
        }
        let open = self.open(settings)?;
        let principals_sql = Sql::Text(serde_json::to_string(principals)?);
        let Some(selection) = self.select(
            "loci_listing",
            request.filter.as_ref(),
            settings,
            (principals, &principals_sql),
            open,
        )?
        else {
            return Ok(None);
        };
        // The full-text table holds every index's rows, and a document's row leaves it with
        // the document, so when no other index holds documents every row is this index's.
        // Otherwise rows are kept to this index by its row IDs, read once from the name
        // index, instead of a documents lookup per row.
        let members: Option<HashSet<i64>> = if selection.candidates.is_none()
            && self.db.query_row(
                "SELECT EXISTS (SELECT 1 FROM loci_documents WHERE idx<?1)
                     OR EXISTS (SELECT 1 FROM loci_documents WHERE idx>?1)",
                [&self.index],
                |r| r.get::<_, bool>(0),
            )? {
            let mut statement = self
                .db
                .prepare_cached("SELECT rowid FROM loci_documents WHERE idx=?1")?;
            let rows = statement.query_map([&self.index], |r| r.get(0))?;
            Some(rows.collect::<rusqlite::Result<_>>()?)
        } else {
            None
        };
        let mut matches = Matches::new(words.clone());
        let all: Vec<usize> = (0..matches.words.len()).collect();
        self.lists(&selection, &mut matches, &all, |rowid| {
            members.as_ref().is_none_or(|m| m.contains(&rowid))
        })?;
        // A document whose ID or SKU is the text ranks first even without a word match.
        let mut statement = self.db.prepare(&format!(
            "SELECT d.rowid, d.body FROM loci_documents d
             WHERE d.rowid IN (SELECT rowid FROM loci_fts WHERE loci_fts MATCH ?3)
             AND +d.idx=?1{ACCESS}
             AND (d.id=?4 COLLATE NOCASE OR json_extract(d.body,'$.fields.sku')=?4 COLLATE NOCASE)"
        ))?;
        let mut rows = statement.query(rusqlite::params![
            self.index,
            serde_json::to_string(principals)?,
            format!("identifiers : \"{}\"", text.replace('"', "\"\"")),
            text
        ])?;
        while let Some(row) = rows.next()? {
            let document: Document = serde_json::from_str(&row.get::<_, String>(1)?)?;
            if request
                .filter
                .as_ref()
                .is_none_or(|f| f.matches(&document, settings))
            {
                matches.identifiers.insert(row.get(0)?, document);
            }
        }
        drop(rows);
        drop(statement);
        matches.weigh(selection.total);
        // A question borrows up to four long words from its best match, adds up to 24
        // documents holding them, and ranks every match again with them, as the scan does.
        let mut asked = false;
        if question && matches.rowids().next().is_some() {
            let top = self.best(&matches, boosts, text, 1, false)?;
            let extra: BTreeSet<String> = top
                .first()
                .map(|best| evidence_terms(&best.document, &matches.held))
                .unwrap_or_default()
                .into_iter()
                .collect();
            if !extra.is_empty() {
                if !plain(&extra) {
                    return Ok(None);
                }
                asked = true;
                let mut universe: HashSet<i64> = matches.rowids().collect();
                let expression = extra
                    .iter()
                    .map(|term| format!("\"{term}\""))
                    .collect::<Vec<_>>()
                    .join(" OR ");
                let mut statement = self.db.prepare(&format!(
                    "SELECT d.rowid, d.body FROM loci_fts
                     JOIN loci_documents d ON d.rowid = loci_fts.rowid
                     WHERE loci_fts MATCH ?3 AND d.idx=?1{ACCESS}
                     LIMIT 24"
                ))?;
                let mut rows = statement.query(rusqlite::params![
                    self.index,
                    serde_json::to_string(principals)?,
                    expression
                ])?;
                let mut added = Vec::new();
                while let Some(row) = rows.next()? {
                    let rowid: i64 = row.get(0)?;
                    if universe.contains(&rowid) {
                        continue;
                    }
                    let document: Document = serde_json::from_str(&row.get::<_, String>(1)?)?;
                    if request
                        .filter
                        .as_ref()
                        .is_none_or(|f| f.matches(&document, settings))
                    {
                        added.push(rowid);
                    }
                }
                drop(rows);
                drop(statement);
                universe.extend(&added);
                // A borrowed document held no query word, or the index would list it.
                let mut extended = Matches::new(matches.held.union(&extra).cloned().collect());
                if extended.words.len() > 64 {
                    return Ok(None);
                }
                let moved: Vec<usize> = matches
                    .words
                    .iter()
                    .map(|w| extended.words.binary_search(w).expect("a kept word"))
                    .collect();
                for (rowid, mask) in &matches.masks {
                    let mut remapped = 0;
                    for (bit, to) in moved.iter().enumerate() {
                        if mask & (1 << bit) != 0 {
                            remapped |= 1 << to;
                        }
                    }
                    extended.masks.insert(*rowid, remapped);
                }
                for rowid in &added {
                    extended.masks.entry(*rowid).or_insert(0);
                }
                let fresh: Vec<usize> = extra
                    .iter()
                    .map(|w| extended.words.binary_search(w).expect("a borrowed word"))
                    .collect();
                self.lists(&selection, &mut extended, &fresh, |rowid| {
                    universe.contains(&rowid)
                })?;
                extended.identifiers = std::mem::take(&mut matches.identifiers);
                extended.weigh(universe.len().max(1));
                matches = extended;
            }
        }
        let total = matches.rowids().count();
        if total > request.match_limit.clamp(1, 100_000) {
            return Ok(None);
        }
        let mut facets = BTreeMap::new();
        if !request.facets.is_empty() {
            self.db.execute_batch(
                "CREATE TEMP TABLE IF NOT EXISTS loci_text(doc INTEGER PRIMARY KEY);
                 DELETE FROM temp.loci_text;",
            )?;
            let mut insert = self
                .db
                .prepare_cached("INSERT INTO temp.loci_text(doc) VALUES (?1)")?;
            // In row ID order the inserts append to the table's B-tree.
            let mut rowids: Vec<i64> = matches.rowids().collect();
            rowids.sort_unstable();
            for rowid in rowids {
                insert.execute([rowid])?;
            }
            for key in &request.facets {
                let Some(buckets) = self.facet(
                    key,
                    settings,
                    Some("SELECT doc FROM temp.loci_text"),
                    &selection.params,
                )?
                else {
                    return Ok(None);
                };
                facets.insert(key.clone(), buckets);
            }
        }
        let wanted = request.offset.saturating_add(request.limit);
        let hits: Vec<Document> = self
            .best(&matches, boosts, text, wanted, true)?
            .into_iter()
            .skip(request.offset)
            .take(request.limit)
            .map(|scored| scored.document)
            .collect();
        let highlights = if request.highlight {
            hits.iter()
                .map(|doc| (doc.id.clone(), offsets(&doc.text, &matches.held, &[])))
                .collect()
        } else {
            BTreeMap::new()
        };
        #[cfg(test)]
        ANSWERED.with(|count| {
            let (all, questions) = count.get();
            count.set((all + 1, questions + usize::from(asked)));
        });
        #[cfg(not(test))]
        let _ = asked;
        Ok(Some(SearchPage {
            generation: self.generation,
            total,
            hits,
            facets,
            aggregations: BTreeMap::new(),
            highlights,
            next_cursor: None,
            exact: true,
            limit_reason: None,
            total_groups: None,
            inner_hits: BTreeMap::new(),
            nested_facets: BTreeMap::new(),
        }))
    }

    /// Set the bits `bits` of `matches.words` on the readable matches that hold each word
    /// and that `keep` accepts.
    fn lists(
        &self,
        selection: &Selection,
        matches: &mut Matches,
        bits: &[usize],
        keep: impl Fn(i64) -> bool,
    ) -> Result<()> {
        let sql = match &selection.candidates {
            None => "SELECT rowid FROM loci_fts WHERE loci_fts MATCH ?3
                     AND ?1 IS NOT NULL AND ?2 IS NOT NULL"
                .to_owned(),
            // The unary plus keeps SQLite reading the word's postings first.
            Some(sql) => format!(
                "SELECT m.rowid FROM loci_fts m WHERE loci_fts MATCH ?3
                 AND +m.rowid IN ({sql}) AND ?1 IS NOT NULL AND ?2 IS NOT NULL"
            ),
        };
        let mut statement = self.db.prepare(&sql)?;
        for &bit in bits {
            let mut params = selection.params.clone();
            params.push(Sql::Text(format!("\"{}\"", matches.words[bit])));
            let mut rows = statement.query(params_from_iter(&params))?;
            while let Some(row) = rows.next()? {
                let rowid = row.get(0)?;
                if keep(rowid) {
                    *matches.masks.entry(rowid).or_default() |= 1 << bit;
                }
            }
        }
        Ok(())
    }

    /// The first `wanted` matches in ranking order, reading matches best bound first until
    /// no unread match can enter. Ranking puts ID or SKU matches first when
    /// `identifiers_first`, then orders by score, then by ID.
    fn best(
        &self,
        matches: &Matches,
        boosts: &BTreeMap<String, f64>,
        text: &str,
        wanted: usize,
        identifiers_first: bool,
    ) -> Result<Vec<Scored>> {
        let order = |a: &Scored, b: &Scored| -> Ordering {
            b.identifier
                .cmp(&a.identifier)
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| a.document.id.cmp(&b.document.id))
        };
        let scored = |document: Document, mask: u64| Scored {
            score: matches.score(&document, mask, boosts),
            identifier: identifiers_first && exact_identifier(&document, text),
            document,
        };
        let mut pool: Vec<Scored> = matches
            .identifiers
            .iter()
            .map(|(rowid, document)| {
                scored(
                    document.clone(),
                    matches.masks.get(rowid).copied().unwrap_or(0),
                )
            })
            .collect();
        let mut groups = BTreeMap::<u64, Vec<i64>>::new();
        for (rowid, mask) in &matches.masks {
            if !matches.identifiers.contains_key(rowid) {
                groups.entry(*mask).or_default().push(*rowid);
            }
        }
        let mut groups: Vec<(f64, u64, Vec<i64>)> = groups
            .into_iter()
            .map(|(mask, mut rowids)| {
                rowids.sort_unstable();
                (matches.bound(mask), mask, rowids)
            })
            .collect();
        groups.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        // Whether the last wanted match beats every unread match whose bound is `ceiling`:
        // those score below it and are never ID or SKU matches.
        let settled = |pool: &mut Vec<Scored>, ceiling: f64| -> bool {
            if pool.len() < wanted {
                return false;
            }
            pool.sort_by(order);
            pool.truncate(wanted);
            pool.last()
                .is_none_or(|last| last.identifier || last.score >= ceiling)
        };
        'groups: for (ceiling, mask, rowids) in &groups {
            for chunk in rowids.chunks(BATCH) {
                if settled(&mut pool, *ceiling) {
                    break 'groups;
                }
                for document in self.by_rowid(chunk)? {
                    pool.push(scored(document, *mask));
                }
            }
        }
        pool.sort_by(order);
        pool.truncate(wanted);
        Ok(pool)
    }
}

#[cfg(test)]
mod tests {
    use super::ANSWERED;
    use crate::store::{Catalog, Document, Mutation, SearchRequest};
    use serde_json::{Value, json};

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % n
        }

        fn pick<T: Clone>(&mut self, items: &[T]) -> T {
            items[self.below(items.len() as u64) as usize].clone()
        }

        fn words(&mut self, most: u64) -> String {
            (0..self.below(most + 1))
                .map(|_| self.pick(&WORDS))
                .collect::<Vec<_>>()
                .join(" ")
        }
    }

    const WORDS: [&str; 19] = [
        "oak", "table", "chair", "lamp", "red", "Blue", "wood", "coffee", "sofa", "couch", "desk",
        "small", "p7", "acme", "walnut", "marble", "velvet", "drawer", "cushion",
    ];

    #[test]
    fn ranked_text_search_returns_what_the_scan_returns() -> anyhow::Result<()> {
        for (restricted, other) in [(false, false), (false, true), (true, true)] {
            compare_with_scan(restricted, other)?;
        }
        Ok(())
    }

    fn compare_with_scan(restricted: bool, other: bool) -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        catalog.create_index_with_settings(
            "shop",
            &json!({
                "mappings": {"brand": "keyword", "price": "integer", "tags": "keyword[]"},
                "boosts": {"brand": 3.0},
                "synonyms": {"sofa": ["couch"]},
            }),
        )?;
        // Another index's documents share the full-text table and must never appear.
        catalog.create_index("other")?;
        let mut random = Random(0x9E37_79B9_7F4A_7C15);
        let mut mutations = Vec::new();
        let mut others = Vec::new();
        for n in 0..400 {
            let mut fields = serde_json::Map::new();
            fields.insert("title".into(), json!(random.words(4)));
            if random.below(3) == 0 {
                fields.insert(
                    "brand".into(),
                    json!(random.pick(&["acme", "oak", "lumen"])),
                );
            }
            if random.below(2) == 0 {
                fields.insert("price".into(), json!(random.below(50)));
            }
            if random.below(3) == 0 {
                fields.insert("tags".into(), json!([random.words(1), random.words(1)]));
            }
            if random.below(20) == 0 {
                fields.insert("sku".into(), json!(random.pick(&["LAMP", "oak-1", "desk"])));
            }
            let readers = match random.below(4) {
                0 if restricted => vec!["alice".to_owned()],
                _ => Vec::new(),
            };
            let document = Document {
                id: format!("p{n}"),
                revision: "1".into(),
                text: random.words(12),
                fields: fields.into_iter().collect(),
                readers,
                embed: true,
            };
            others.push(Mutation::Upsert {
                document: document.clone(),
            });
            mutations.push(Mutation::Upsert { document });
        }
        catalog.bulk("shop", &mutations)?;
        if other {
            catalog.bulk("other", &others[..100])?;
        }
        let snapshot = catalog.snapshot("shop")?;
        let (before, asked_before) = ANSWERED.with(|count| count.get());
        for _ in 0..1500 {
            let mut request = json!({
                "text": format!("{} {}", random.pick(&WORDS), random.words(3)),
                "offset": random.pick(&[0, 0, 0, 3, 20, 390]),
                "limit": random.pick(&[0, 1, 5, 10, 50]),
                "highlight": random.below(3) == 0,
            });
            match random.below(5) {
                0 => request["filter"] = json!({"op": "eq", "field": "brand", "value": "acme"}),
                1 => {
                    request["filter"] =
                        json!({"op": "range", "field": "price", "gte": random.below(50)})
                }
                _ => {}
            }
            if random.below(2) == 0 {
                request["facets"] = json!(["brand"]);
            }
            if random.below(10) == 0 {
                request["match_limit"] = json!(random.pick(&[1, 30]));
            }
            match random.below(10) {
                0 => request["text"] = json!(random.pick(&["LAMP", "p7", "oak-1"])),
                // Eight or more distinct words make a question.
                1 | 2 => {
                    let skip = random.below(8) as usize;
                    request["text"] =
                        json!(WORDS[skip..skip + 8 + random.below(4) as usize].join(" "));
                }
                _ => {}
            }
            let request: SearchRequest = serde_json::from_value(request)?;
            let principals = if random.below(2) == 0 {
                vec!["alice".to_owned()]
            } else {
                Vec::new()
            };
            let fast = snapshot.search(&request, &principals)?;
            let scan = snapshot.search_by_scan(&request, &principals)?;
            let ids = |page: &crate::store::SearchPage| {
                page.hits.iter().map(|d| d.id.clone()).collect::<Vec<_>>()
            };
            assert_eq!(ids(&fast), ids(&scan), "{request:?}");
            assert_eq!(fast.total, scan.total, "{request:?}");
            assert_eq!(fast.exact, scan.exact, "{request:?}");
            assert_eq!(
                serde_json::to_value(&fast.facets)?,
                serde_json::to_value(&scan.facets)?,
                "{request:?}"
            );
            assert_eq!(
                serde_json::to_value(&fast.highlights)?,
                serde_json::to_value(&scan.highlights)?,
                "{request:?}"
            );
            let _: Value = serde_json::to_value(&fast)?;
        }
        let (answered, asked) = ANSWERED.with(|count| count.get());
        let (answered, asked) = (answered - before, asked - asked_before);
        assert!(answered > 700, "the ranked path answered only {answered}");
        assert!(
            asked > 100,
            "the ranked path answered only {asked} questions"
        );
        Ok(())
    }
}
