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
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::OnceLock;

pub struct Overlay {
    passages: Vec<Passage>,
    frequencies: Vec<BTreeMap<String, usize>>,
    removed: HashSet<String>,
    /// Which indexed passages stay visible, computed on first use. One overlay serves one
    /// index, so the mask is shared by every search through it.
    visible: OnceLock<Vec<bool>>,
}

impl Overlay {
    /// `passages` are the current versions of changed documents that the reader may see.
    /// `removed` names every changed document, deleted or rewritten, whose indexed copy must
    /// no longer be returned. Vectors are normalized here.
    pub fn new(mut passages: Vec<Passage>, removed: HashSet<String>) -> Result<Self> {
        for passage in &mut passages {
            ensure!(
                removed.contains(&passage.document),
                "overlay passage {} belongs to a document not marked as changed",
                passage.id
            );
            passage.vector = normalize(&passage.vector, passage.vector.len())
                .with_context(|| format!("overlay passage {}", passage.id))?;
        }
        let frequencies = passages
            .iter()
            .map(|passage| frequencies(&passage.text))
            .collect();
        Ok(Self {
            passages,
            frequencies,
            removed,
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
            let conn = engine.conn.get()?;
            let mut statement = conn.prepare("SELECT rowid, document FROM artifacts")?;
            let mut rows = statement.query([])?;
            while let Some(row) = rows.next()? {
                if self.removed.contains(&row.get::<_, String>(1)?) {
                    mask[row.get::<_, usize>(0)?] = false;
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
        for (passage, document) in overlay.passages.iter().zip(&overlay.frequencies) {
            ensure!(
                passage.vector.len() == vector.len(),
                "overlay passage {} has {} dimensions, the index {}",
                passage.id,
                passage.vector.len(),
                vector.len()
            );
            let matched = weights
                .iter()
                .filter(|(term, _)| document.contains_key(*term))
                .map(|(_, weight)| weight)
                .sum::<f64>();
            let similarity = f64::from(cosine(&vector, &passage.vector));
            result.work.rerank_vector_comparisons += 1;
            result.candidates.push(passage.id.clone());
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
                score: rerank.score(matched / total, similarity, 0.0),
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
