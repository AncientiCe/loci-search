//! Palace walk: after reranking, follow title-mention links (or regions) from the top
//! hits to passages the first round missed, the second hop of a multi-hop question.
//!
//! A walked passage gets the reranker's own score (cosine and query-term coverage), plus
//! a gated bonus `lambda * seed * link * complementarity`: the seed's score relative to
//! the top hit, the link weight (a hub penalty `1 / ln(e + in-degree)`, split over the
//! passages one ambiguous title names), and the share of query IDF weight the walked
//! passage covers that its seed lacks. The first `protect` hits keep their places.
use crate::{
    cosine,
    index::Engine,
    links::Links,
    ranking::{RegionalRerank, Work, looks_like_identifier},
    regional::RegionalIndex,
    topology::Topology,
};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

/// In-links read per seed when `incoming` is on; hub titles have tens of thousands.
pub const MAX_IN_SCAN: usize = 64;

/// Which stored associations the walk follows from a seed.
#[derive(
    Clone, Copy, Debug, Default, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize,
)]
#[serde(rename_all = "snake_case")]
pub enum WalkVariant {
    /// Title-mention links only.
    #[default]
    Links,
    /// Links admitted only into the seed's place: its leaf regions and the leaves
    /// region edges join to them.
    Places,
    /// Links, with an ambiguous title resolved to the passages in the seed's place
    /// when any are (all of them, split, otherwise).
    Disambiguate,
    /// Control without links: members of the seed's leaf regions, best scored first.
    Region,
}

impl WalkVariant {
    pub const ALL: [Self; 4] = [Self::Links, Self::Places, Self::Disambiguate, Self::Region];
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WalkConfig {
    /// Top reranked hits to walk from.
    pub seeds: usize,
    /// Best walked passages kept per seed.
    pub per_seed: usize,
    /// Walked passages added in total.
    pub max_walked: usize,
    /// Weight of the gated bonus; 0 ranks walked passages by the reranker score alone.
    pub lambda: f64,
    /// Leading hits a walked passage may not displace.
    pub protect: usize,
    /// Also follow in-links (passages that mention the seed), at most [`MAX_IN_SCAN`].
    #[serde(default)]
    pub incoming: bool,
    #[serde(default)]
    pub variant: WalkVariant,
}

impl WalkConfig {
    pub(crate) fn validate(&self) -> Result<()> {
        ensure!(
            self.seeds > 0 && self.per_seed > 0 && self.max_walked > 0,
            "walk seeds, per-seed and total budgets must be positive"
        );
        ensure!(
            self.lambda.is_finite() && self.lambda >= 0.0,
            "walk lambda must be a non-negative number"
        );
        Ok(())
    }
}

/// Leaf regions of every passage, inverted from the topology's leaf memberships.
pub(crate) struct Places {
    offsets: Vec<u32>,
    leaves: Vec<u32>,
}

impl Places {
    pub(crate) fn build(topology: &Topology, passages: usize) -> Self {
        let leaf = |region: &usize| topology.regions[*region].children.is_empty();
        let mut counts = vec![0_u32; passages];
        for region in (0..topology.members.len()).filter(leaf) {
            for &member in &topology.members[region] {
                counts[member] += 1;
            }
        }
        let mut offsets = Vec::with_capacity(passages + 1);
        offsets.push(0_u32);
        for count in counts {
            offsets.push(offsets[offsets.len() - 1] + count);
        }
        let mut cursor = offsets.clone();
        let mut leaves = vec![0; offsets[passages] as usize];
        for region in (0..topology.members.len()).filter(leaf) {
            for &member in &topology.members[region] {
                leaves[cursor[member] as usize] = region as u32;
                cursor[member] += 1;
            }
        }
        Self { offsets, leaves }
    }

    pub(crate) fn leaves(&self, id: usize) -> &[u32] {
        &self.leaves[self.offsets[id] as usize..self.offsets[id + 1] as usize]
    }
}

/// What a walk reads: the prepared index, links and places, and the query's scoring.
pub(crate) struct Context<'a> {
    pub engine: &'a Engine,
    pub index: &'a RegionalIndex,
    pub links: &'a Links,
    pub places: &'a Places,
    pub query: &'a str,
    pub vector: &'a [f32],
    /// IDF weight per query term, as the reranker's coverage uses.
    pub weights: &'a BTreeMap<String, f64>,
    pub rerank: RegionalRerank,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Walked {
    pub id: usize,
    pub score: f64,
    pub seed: usize,
}

/// Passages one step from the top of `ranked` (sorted, with reranker scores) that it
/// lacks, best first. Empty for identifier queries and an empty link graph.
pub(crate) fn walk(
    context: &Context<'_>,
    ranked: &[(usize, f64)],
    config: &WalkConfig,
    work: &mut Work,
) -> Vec<Walked> {
    let Context {
        engine,
        index,
        links,
        places,
        ..
    } = *context;
    if ranked.is_empty() || links.edges() == 0 || looks_like_identifier(context.query) {
        work.walk_seeds = Some(0);
        work.walk_edges_read = Some(0);
        work.walk_added = Some(0);
        return Vec::new();
    }
    let weights = context.weights.values().copied().collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>().max(f64::EPSILON);
    let masked = weights.len() <= 64;
    let mask_weight = |mask: u64| {
        weights
            .iter()
            .take(64)
            .enumerate()
            .filter(|(bit, _)| mask & (1 << bit) != 0)
            .map(|(_, weight)| weight)
            .sum::<f64>()
    };
    let present = ranked.iter().map(|&(id, _)| id).collect::<HashSet<_>>();
    let matcher = index.matcher(context.weights);
    let top = ranked[0].1;
    // Reranker score and term mask per target, shared across seeds.
    let mut scored = HashMap::<usize, (f64, u64)>::new();
    let mut best = HashMap::<usize, Walked>::new();
    let mut edges_read = 0;
    let seeds = &ranked[..config.seeds.min(ranked.len())];
    for &(seed, seed_score) in seeds {
        let relative = if top > 0.0 {
            (seed_score / top).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let seed_mask = matcher.covered(seed);
        let own = places.leaves(seed);
        let place = || {
            own.iter()
                .flat_map(|&leaf| {
                    std::iter::once(leaf).chain(
                        engine.topology.regions[leaf as usize]
                            .edges
                            .iter()
                            .map(|edge| edge.target as u32),
                    )
                })
                .collect::<HashSet<_>>()
        };
        let in_place = |place: &HashSet<u32>, id: usize| {
            places.leaves(id).iter().any(|leaf| place.contains(leaf))
        };
        // (target, link weight) pairs one step from the seed.
        let mut neighbors = Vec::<(usize, f64)>::new();
        if config.variant == WalkVariant::Region {
            // Members of the seed's leaves, cut to the `per_seed` nearest by cosine.
            let mut seen = HashSet::new();
            let mut nearest = Vec::new();
            for &leaf in own {
                for &member in &engine.topology.members[leaf as usize] {
                    edges_read += 1;
                    if !present.contains(&member) && seen.insert(member) {
                        nearest.push((cosine(context.vector, &engine.vectors[member]), member));
                    }
                }
            }
            work.rerank_vector_comparisons += nearest.len();
            nearest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            neighbors.extend(
                nearest
                    .into_iter()
                    .take(config.per_seed)
                    .map(|(_, member)| (member, 1.0)),
            );
        } else {
            let place = match config.variant {
                WalkVariant::Places | WalkVariant::Disambiguate => place(),
                _ => HashSet::new(),
            };
            let outgoing = links.outgoing(seed);
            edges_read += outgoing.len();
            let mut groups = HashMap::<u64, Vec<usize>>::new();
            for &target in outgoing {
                let key = links.title_key(target as usize);
                // Untitled targets cannot share an ambiguous title.
                let key = if key == 0 {
                    u64::MAX - u64::from(target)
                } else {
                    key
                };
                groups.entry(key).or_default().push(target as usize);
            }
            let mut groups = groups.into_values().collect::<Vec<_>>();
            groups.sort_unstable_by_key(|group| group[0]);
            for mut group in groups {
                match config.variant {
                    WalkVariant::Places => group.retain(|&id| in_place(&place, id)),
                    WalkVariant::Disambiguate if group.len() > 1 => {
                        let local = group
                            .iter()
                            .copied()
                            .filter(|&id| in_place(&place, id))
                            .collect::<Vec<_>>();
                        if !local.is_empty() {
                            group = local;
                        }
                    }
                    _ => {}
                }
                let share = 1.0 / group.len().max(1) as f64;
                neighbors.extend(
                    group
                        .into_iter()
                        .map(|id| (id, share * hub_penalty(links, id))),
                );
            }
            if config.incoming {
                let incoming = &links.incoming(seed)[..links.incoming(seed).len().min(MAX_IN_SCAN)];
                edges_read += incoming.len();
                neighbors.extend(
                    incoming
                        .iter()
                        .map(|&id| id as usize)
                        .filter(|&id| config.variant != WalkVariant::Places || in_place(&place, id))
                        .map(|id| (id, hub_penalty(links, id))),
                );
            }
        }
        let mut walked = Vec::new();
        for (target, link) in neighbors {
            if present.contains(&target) {
                continue;
            }
            let (base, mask) = *scored.entry(target).or_insert_with(|| {
                let mask = matcher.covered(target);
                let matched = if masked {
                    mask_weight(mask)
                } else {
                    index.coverage(target, context.weights)
                };
                let similarity = f64::from(cosine(context.vector, &engine.vectors[target]));
                work.rerank_vector_comparisons += 1;
                (context.rerank.score(matched / total, similarity, 0.0), mask)
            });
            let complement = mask_weight(mask & !seed_mask) / total;
            let score = base + config.lambda * relative * link * complement;
            walked.push(Walked {
                id: target,
                score,
                seed,
            });
        }
        // Several links from one seed to one target keep the best.
        walked.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        walked.dedup_by_key(|walked| walked.id);
        walked.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
        walked.truncate(config.per_seed);
        for candidate in walked {
            best.entry(candidate.id)
                .and_modify(|kept| {
                    if candidate.score > kept.score {
                        *kept = candidate;
                    }
                })
                .or_insert(candidate);
        }
    }
    let mut walked = best.into_values().collect::<Vec<_>>();
    walked.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.id.cmp(&b.id)));
    walked.truncate(config.max_walked);
    work.walk_seeds = Some(seeds.len());
    work.walk_edges_read = Some(edges_read);
    work.walk_added = Some(walked.len());
    walked
}

fn hub_penalty(links: &Links, id: usize) -> f64 {
    1.0 / (std::f64::consts::E + links.incoming(id).len() as f64).ln()
}

/// Insert walked entries after the first `protect`, keeping best-first order by
/// `key` (score descending, then passage id), the reranker's own order.
pub(crate) fn merge<T>(
    ranked: &mut Vec<T>,
    walked: impl IntoIterator<Item = T>,
    protect: usize,
    key: impl Fn(&T) -> (f64, usize),
) {
    let mut tail = ranked.split_off(protect.min(ranked.len()));
    tail.extend(walked);
    tail.sort_by(|a, b| {
        let ((a_score, a_id), (b_score, b_id)) = (key(a), key(b));
        b_score.total_cmp(&a_score).then(a_id.cmp(&b_id))
    });
    ranked.append(&mut tail);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_keeps_the_protected_prefix_and_score_order() {
        let mut ranked = vec![(0, 0.9), (1, 0.8), (2, 0.5)];
        merge(&mut ranked, [(7, 0.95), (8, 0.6)], 1, |&(id, score)| {
            (score, id)
        });
        assert_eq!(ranked, [(0, 0.9), (7, 0.95), (1, 0.8), (8, 0.6), (2, 0.5)]);
        let mut unprotected = vec![(0, 0.9)];
        merge(&mut unprotected, [(3, 0.9)], 0, |&(id, score)| (score, id));
        assert_eq!(unprotected, [(0, 0.9), (3, 0.9)]);
    }

    #[test]
    fn invalid_walks_are_rejected() {
        let valid = WalkConfig {
            seeds: 10,
            per_seed: 16,
            max_walked: 200,
            lambda: 0.05,
            protect: 3,
            incoming: false,
            variant: WalkVariant::Links,
        };
        assert!(valid.validate().is_ok());
        assert!(WalkConfig { seeds: 0, ..valid }.validate().is_err());
        assert!(
            WalkConfig {
                lambda: -1.0,
                ..valid
            }
            .validate()
            .is_err()
        );
    }
}
