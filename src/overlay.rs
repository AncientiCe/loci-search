//! Documents written after an index was built, searched alongside it until the next rebuild.
//!
//! A long-lived search index is rebuilt rarely. Between rebuilds, the documents changed since
//! it was built form an [`Overlay`]: their current passages, and the IDs of every changed
//! document so the index's older copies stay hidden. [`Engine::search_overlay`] searches the
//! index without those copies and scores each overlay passage with the index's own reranker,
//! so fresh and indexed passages compete on one scale.
use crate::{
    Passage, Query, cosine,
    index::{Engine, Source, frequencies},
    normalize,
    ranking::{Hit, SearchResult, Strategy, coverage_weights, rerank_weights},
    terms,
};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::{Arc, OnceLock, RwLock};

/// The indexed passages of each document, read once per index and shared by its overlays.
type DocumentRows = Arc<OnceLock<HashMap<String, Vec<usize>>>>;

/// A number for every term seen in an overlay, shared by the overlays extended from it, so a
/// passage's terms are a short sorted list of numbers that a search can check cheaply.
type Vocabulary = Arc<RwLock<HashMap<String, u32>>>;

pub struct Overlay {
    passages: Vec<Passage>,
    /// The vocabulary numbers of each passage's terms, sorted.
    terms: Vec<Vec<u32>>,
    vocabulary: Vocabulary,
    removed: HashSet<String>,
    rows: DocumentRows,
    /// Which indexed passages stay visible, computed on first use. One overlay serves one
    /// index, so the mask is shared by every search through it.
    visible: OnceLock<Vec<bool>>,
}

/// Normalize `passages`, check each belongs to a document in `changed`, and number their terms.
fn prepare(
    passages: &mut [Passage],
    changed: &HashSet<String>,
    vocabulary: &Vocabulary,
) -> Result<Vec<Vec<u32>>> {
    for passage in passages.iter_mut() {
        ensure!(
            changed.contains(&passage.document),
            "overlay passage {} belongs to a document not marked as changed",
            passage.id
        );
        passage.vector = normalize(&passage.vector, passage.vector.len())
            .with_context(|| format!("overlay passage {}", passage.id))?;
    }
    let mut vocabulary = vocabulary
        .write()
        .map_err(|_| anyhow::anyhow!("overlay vocabulary lock poisoned"))?;
    Ok(passages
        .iter()
        .map(|passage| {
            let mut numbers = frequencies(&passage.text)
                .into_keys()
                .map(|term| {
                    let next = vocabulary.len() as u32;
                    *vocabulary.entry(term).or_insert(next)
                })
                .collect::<Vec<_>>();
            numbers.sort_unstable();
            numbers
        })
        .collect())
}

impl Overlay {
    /// `passages` are the current versions of changed documents that the reader may see.
    /// `removed` names every changed document, deleted or rewritten, whose indexed copy must
    /// no longer be returned. Vectors are normalized here.
    pub fn new(mut passages: Vec<Passage>, removed: HashSet<String>) -> Result<Self> {
        let vocabulary = Vocabulary::default();
        let terms = prepare(&mut passages, &removed, &vocabulary)?;
        Ok(Self {
            passages,
            terms,
            vocabulary,
            removed,
            rows: DocumentRows::default(),
            visible: OnceLock::new(),
        })
    }

    /// This overlay plus later changes: `changed` names the documents written since, and
    /// `passages` their current versions the reader may see. Earlier versions of those
    /// documents leave the overlay. Only the new passages are prepared, so a write costs
    /// what it changed, not everything changed since the index was built.
    pub fn extend(&self, mut passages: Vec<Passage>, changed: HashSet<String>) -> Result<Self> {
        let fresh = prepare(&mut passages, &changed, &self.vocabulary)?;
        let (mut kept, mut terms): (Vec<Passage>, Vec<Vec<u32>>) = self
            .passages
            .iter()
            .zip(&self.terms)
            .filter(|(passage, _)| !changed.contains(&passage.document))
            .map(|(passage, terms)| (passage.clone(), terms.clone()))
            .unzip();
        kept.extend(passages);
        terms.extend(fresh);
        let mut removed = self.removed.clone();
        removed.extend(changed);
        Ok(Self {
            passages: kept,
            terms,
            vocabulary: self.vocabulary.clone(),
            removed,
            rows: self.rows.clone(),
            visible: OnceLock::new(),
        })
    }

    pub fn passages(&self) -> usize {
        self.passages.len()
    }

    pub fn removed(&self) -> usize {
        self.removed.len()
    }

    fn visible(&self, engine: &Engine) -> Result<&[bool]> {
        if let Some(mask) = self.visible.get() {
            return Ok(mask);
        }
        let mut mask = vec![true; engine.ids.len()];
        if !self.removed.is_empty() {
            let rows = match self.rows.get() {
                Some(rows) => rows,
                None => {
                    let mut rows = HashMap::<String, Vec<usize>>::new();
                    let conn = engine.conn.get()?;
                    let mut statement = conn.prepare("SELECT rowid, document FROM artifacts")?;
                    let mut cursor = statement.query([])?;
                    while let Some(row) = cursor.next()? {
                        rows.entry(row.get(1)?).or_default().push(row.get(0)?);
                    }
                    self.rows.get_or_init(|| rows)
                }
            };
            for document in &self.removed {
                for &row in rows.get(document).into_iter().flatten() {
                    mask[row] = false;
                }
            }
        }
        Ok(self.visible.get_or_init(|| mask))
    }
}

impl Engine {
    /// Search this index as if `overlay`'s changes were in it: indexed passages of changed
    /// documents are hidden, and every overlay passage is scored with the same reranker
    /// weights, IDF term coverage from this index's statistics, and cosine similarity. Overlay
    /// passages have no candidate-list ranks, so their rank-fusion term is zero; it carries
    /// weight only for identifier-like queries. Prepare `strategy` first.
    pub fn search_overlay(
        &self,
        query: &Query,
        strategy: Strategy,
        config: &crate::ranking::SearchConfig,
        overlay: &Overlay,
    ) -> Result<SearchResult> {
        ensure!(
            strategy.uses_rescue(),
            "an overlay applies to regional and hybrid search"
        );
        let mut result = if overlay.removed.is_empty() {
            self.search_prepared(query, strategy, config)?
        } else {
            self.search_filtered(query, strategy, config, overlay.visible(self)?)?
        };
        // A walk or route may still reach a hidden passage through a stored link.
        result
            .hits
            .retain(|hit| !overlay.removed.contains(&hit.source.document));
        if overlay.passages.is_empty() {
            return Ok(result);
        }
        let vector = self.query_vector(query)?;
        let query_terms = terms(&query.text).collect::<BTreeSet<_>>();
        let weights = coverage_weights(self, &query_terms)?;
        let total = weights.values().sum::<f64>().max(f64::EPSILON);
        let rerank = rerank_weights(strategy, config, &query.text);
        // Score every overlay passage, but build hits only for the best `limit`: the rest
        // cannot reach the final list, and copying a passage's text and metadata into a hit
        // cost more than scoring it once the overlay holds thousands of passages.
        // Query terms no overlay passage contains have no number and match nothing.
        let numbered = {
            let vocabulary = overlay
                .vocabulary
                .read()
                .map_err(|_| anyhow::anyhow!("overlay vocabulary lock poisoned"))?;
            weights
                .iter()
                .filter_map(|(term, weight)| vocabulary.get(term).map(|&number| (number, *weight)))
                .collect::<Vec<_>>()
        };
        let mut scored = Vec::with_capacity(overlay.passages.len());
        for (index, (passage, terms)) in overlay.passages.iter().zip(&overlay.terms).enumerate() {
            ensure!(
                passage.vector.len() == vector.len(),
                "overlay passage {} has {} dimensions, the index {}",
                passage.id,
                passage.vector.len(),
                vector.len()
            );
            let matched = numbered
                .iter()
                .filter(|(number, _)| terms.binary_search(number).is_ok())
                .map(|(_, weight)| weight)
                .sum::<f64>();
            let similarity = f64::from(cosine(&vector, &passage.vector));
            result.work.rerank_vector_comparisons += 1;
            result.candidates.push(passage.id.clone());
            scored.push((rerank.score(matched / total, similarity, 0.0), index));
        }
        // The same order as the final sort: higher score first, then passage ID.
        let order = |a: &(f64, usize), b: &(f64, usize)| {
            b.0.total_cmp(&a.0)
                .then_with(|| overlay.passages[a.1].id.cmp(&overlay.passages[b.1].id))
        };
        if scored.len() > config.limit {
            scored.select_nth_unstable_by(config.limit, order);
            scored.truncate(config.limit);
        }
        for (score, index) in scored {
            let passage = &overlay.passages[index];
            result.hits.push(Hit {
                source: Source {
                    id: passage.id.clone(),
                    document: passage.document.clone(),
                    revision: passage.revision.clone(),
                    start: passage.start,
                    end: passage.end,
                    text: passage.text.clone(),
                    metadata: passage.metadata.clone(),
                },
                score,
                lexical_rank: None,
                vector_rank: None,
                global_lexical_rank: None,
                graph_rank: None,
                routes: Vec::new(),
                walked_from: None,
            });
        }
        result.hits.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.source.id.cmp(&b.source.id))
        });
        result.hits.truncate(config.limit);
        Ok(result)
    }
}
