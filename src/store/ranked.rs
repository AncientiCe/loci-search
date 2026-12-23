//! Relevance-ranked text search scored from the postings ([`super::postings`]).
//!
//! Each query word's postings list the documents holding it with the word's weighted
//! frequency in each. Kept to the documents the request may read, they give each word's
//! document frequency, every match's score, and the total, without reading a document.
//! Scores add each word's part in word order, as the scan does, so they are the same
//! numbers. Only the page's documents are read, and IDs only for the scores at the page's
//! edge, to break ties. A question's borrowed words are scored the same way.
//!
//! The postings hold words as scoring sees them ([`super::words`]), folded as SQLite's
//! full-text index folds them, so the scan, which finds its matches through that index,
//! finds the same documents.
use super::ACCESS;
use super::fields;
use super::postings;
use super::query::{
    Asked, RARER, SearchPage, SearchRequest, StandIns, edits, evidence_terms, exact_identifier,
    offsets, saturate, typed_frequency, word_parts,
};
use super::scores::{Scores, Sum};
use super::tally;
use super::{Document, Snapshot};
use anyhow::{Result, ensure};
use rusqlite::types::Value as Sql;
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

#[cfg(test)]
thread_local! {
    /// Searches this path answered, and questions among them.
    pub(super) static ANSWERED: std::cell::Cell<[usize; 2]> = const { std::cell::Cell::new([0; 2]) };
}

/// Up to this many documents are read to see whether their ID or SKU is the search text;
/// few in tests, so that they also reach the full-text lookup used beyond it.
const IDENTIFIED: usize = if cfg!(test) { 2 } else { 64 };

/// How many documents a question borrows.
const BORROWED: usize = 24;

/// The matches of a set of words: each word's postings kept to the readable documents, and
/// the documents matched by ID or SKU.
struct Matches<'a> {
    words: BTreeSet<String>,
    lists: Vec<Vec<(i64, f64)>>,
    stand_ins: Vec<StandIns>,
    /// The word being typed, and the documents with words that begin like it.
    typing: Option<&'a str>,
    typed: Vec<(i64, f64)>,
    identifiers: BTreeMap<i64, Document>,
}

impl Matches<'_> {
    /// Every match's score among `population` documents, which include `added` whatever
    /// their words. Each word adds its part in word order and the word being typed last, the
    /// order in which the scan adds them.
    fn scores(&self, population: usize, added: &[i64]) -> Scores {
        let documents: BTreeMap<&str, usize> = self
            .words
            .iter()
            .map(String::as_str)
            .zip(self.lists.iter().map(Vec::len))
            .collect();
        let (mut parts, typed) = word_parts(
            self.words.iter(),
            &self.stand_ins,
            |word| documents.get(word).copied().unwrap_or(0),
            (self.typing, self.typed.len()),
            population,
        );
        parts.push(typed);
        let lists: Vec<&[(i64, f64)]> = self
            .lists
            .iter()
            .chain([&self.typed])
            .map(Vec::as_slice)
            .collect();
        let also: Vec<i64> = self.identifiers.keys().chain(added).copied().collect();
        Scores::new(
            &lists,
            |at, frequency| parts[at] * saturate(frequency),
            &also,
        )
    }

    /// The row IDs of the documents whose ID or SKU may be `text`: those holding all its
    /// words, each with at least the weight of an ID or SKU. `None` when they are too many
    /// to read, or when a word has no list.
    fn identified(&self, text: &str, boosts: &BTreeMap<String, f64>) -> Option<Vec<i64>> {
        let boost = |name: &str| boosts.get(name).copied().unwrap_or(4.0);
        let least = boost("id").min(boost("sku"));
        let own: BTreeSet<String> = super::words::words(text).collect();
        let mut lists = own
            .iter()
            .map(|word| Some(&self.lists[self.words.iter().position(|w| w == word)?]))
            .collect::<Option<Vec<_>>>()?;
        lists.sort_by_key(|list| list.len());
        let (shortest, others) = lists.split_first()?;
        let mut found = Vec::new();
        for (rowid, weight) in *shortest {
            let holds = |list: &&Vec<(i64, f64)>| {
                list.binary_search_by_key(rowid, |(rowid, _)| *rowid)
                    .is_ok_and(|at| list[at].1 >= least)
            };
            if *weight >= least && others.iter().all(holds) {
                if found.len() == IDENTIFIED {
                    return None;
                }
                found.push(*rowid);
            }
        }
        Some(found)
    }
}

impl Snapshot {
    /// The readable documents with words that begin like `start`, and the frequency those
    /// give it in each. Lists are read and added one at a time, in word order: a short start
    /// can begin a tenth of all words.
    fn typed(&self, start: &str, readable: Option<&tally::Members>) -> Result<Vec<(i64, f64)>> {
        let ends: (Option<i64>, Option<i64>) = self.db.query_row(
            "SELECT (SELECT min(rowid) FROM loci_documents), (SELECT max(rowid) FROM loci_documents)",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )?;
        let (Some(first), Some(last)) = ends else {
            return Ok(Vec::new());
        };
        let begun = |title: bool| -> Result<Scores> {
            let mut sum = Sum::over(first, last);
            postings::starting(&self.db, &self.index, title, start, |list| {
                sum.add(&list, |weight| weight);
            })?;
            Ok(sum.finish(&[]))
        };
        let (all, title) = (begun(false)?, begun(true)?);
        let mut typed = Vec::with_capacity(all.len());
        all.each(|rowid, all| {
            if readable.is_none_or(|readable| readable.contains(rowid)) {
                let title = title.get(rowid).unwrap_or(0.0);
                typed.push((rowid, typed_frequency(all, title)));
            }
        });
        Ok(typed)
    }

    /// The page for a relevance-ranked text search, or `None` when it needs the scan. The
    /// caller has ruled out analyzed fields.
    pub(super) fn ranked(
        &self,
        request: &SearchRequest,
        principals: &[String],
        settings: &Value,
        asked: Asked,
    ) -> Result<Option<SearchPage>> {
        let Asked {
            words,
            prefixes,
            fuzzy,
            question,
        } = asked;
        let text = request.text.trim();
        if words.is_empty()
            // The stored weights hold the index's boosts, not a request's.
            || !request.boosts.is_empty()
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
        // Postings hold this index's documents; a filter or restricted readers narrow them
        // to the stored selection.
        let readable = match &selection.candidates {
            None => None,
            Some(sql) => {
                let mut statement = self.db.prepare(&format!(
                    "SELECT doc FROM ({sql}) WHERE ?1 IS NOT NULL AND ?2 IS NOT NULL"
                ))?;
                let rows = statement
                    .query_map(rusqlite::params_from_iter(&selection.params), |r| r.get(0))?;
                Some(tally::Matches::new(rows.collect::<rusqlite::Result<_>>()?).members())
            }
        };
        let list = |word: &String, keep: &dyn Fn(i64) -> bool| -> Result<Vec<(i64, f64)>> {
            let mut list = postings::read(&self.db, &self.index, word)?;
            list.retain(|(rowid, _)| keep(*rowid));
            Ok(list)
        };
        let own = |word: &String| match &readable {
            Some(readable) => list(word, &|rowid| readable.contains(rowid)),
            None => postings::read(&self.db, &self.index, word),
        };
        let mut lists: BTreeMap<String, Vec<(i64, f64)>> = words
            .iter()
            .map(|word| Ok((word.clone(), own(word)?)))
            .collect::<Result<_>>()?;
        let typing = prefixes.first().map(String::as_str);
        let typed = match typing {
            Some(start) => self.typed(start, readable.as_ref())?,
            None => Vec::new(),
        };
        let mut stand_ins = Vec::new();
        if fuzzy {
            for word in words {
                let letters: Vec<char> = word.chars().collect();
                let budget = edits(&letters);
                let holding = if typing == Some(word) {
                    typed.len()
                } else {
                    lists[word].len()
                };
                // No word is common enough to stand in for one this common.
                if budget == 0 || holding * RARER >= selection.total {
                    continue;
                }
                let mut near = Vec::new();
                let mut found = BTreeMap::new();
                for (distance, word) in postings::near(&self.db, &self.index, &letters, budget)? {
                    let list = own(&word)?;
                    near.push((distance, list.len(), word.clone()));
                    found.insert(word, list);
                }
                let chosen = StandIns::choose(word, letters.len(), holding, near, words);
                for (word, _) in chosen.iter().flat_map(|group| &group.near) {
                    if let Some(list) = found.remove(word) {
                        lists.insert(word.clone(), list);
                    }
                }
                stand_ins.extend(chosen);
            }
            ensure!(lists.len() <= 512, "at most 512 expanded query terms");
        }
        let mut matches = Matches {
            words: lists.keys().cloned().collect(),
            lists: lists.into_values().collect(),
            stand_ins,
            typing,
            typed,
            identifiers: BTreeMap::new(),
        };
        // A document whose ID or SKU is the text ranks first even without a word match.
        // The lists already keep to the filter and the readers.
        if let Some(found) = matches.identified(text, &postings::boosts(settings)?) {
            for (rowid, document) in found.iter().zip(self.by_rowid(&found)?) {
                if exact_identifier(&document, text) {
                    matches.identifiers.insert(*rowid, document);
                }
            }
        } else {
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
        }
        let mut scores = matches.scores(selection.total, &[]);
        // A question borrows up to four long words from its best match, adds up to 24
        // documents holding them, and ranks every match again with them, as the scan does.
        let mut borrowing = false;
        if question && scores.len() > 0 {
            let best = self.top(&scores, &matches.identifiers, text, (1, false))?;
            let top = match best.first() {
                Some(rowid) => self.by_rowid(&[*rowid])?.pop(),
                None => None,
            };
            let extra: BTreeSet<String> = top
                .map(|best| evidence_terms(&best, &matches.words))
                .unwrap_or_default()
                .into_iter()
                .collect();
            if !extra.is_empty() {
                borrowing = true;
                // Every document is readable, so the extra words' postings start with the
                // ones to borrow; otherwise the full-text index finds readable ones.
                let mut borrowed: Vec<Vec<(i64, f64)>> = Vec::new();
                let mut candidates: Vec<(i64, Option<Document>)> = Vec::new();
                if open {
                    for word in &extra {
                        borrowed.push(postings::read(&self.db, &self.index, word)?);
                    }
                    let first: BTreeSet<i64> = borrowed
                        .iter()
                        .flat_map(|list| list.iter().take(BORROWED))
                        .map(|(rowid, _)| *rowid)
                        .collect();
                    candidates.extend(first.into_iter().take(BORROWED).map(|rowid| (rowid, None)));
                } else {
                    let expression = extra
                        .iter()
                        .map(|term| format!("\"{term}\""))
                        .collect::<Vec<_>>()
                        .join(" OR ");
                    let mut statement = self.db.prepare(&format!(
                        "SELECT d.rowid, d.body FROM loci_fts
                     JOIN loci_documents d ON d.rowid = loci_fts.rowid
                     WHERE loci_fts MATCH ?3 AND d.idx=?1{ACCESS}
                     LIMIT {BORROWED}"
                    ))?;
                    let mut rows = statement.query(rusqlite::params![
                        self.index,
                        serde_json::to_string(principals)?,
                        expression
                    ])?;
                    while let Some(row) = rows.next()? {
                        let document = serde_json::from_str(&row.get::<_, String>(1)?)?;
                        candidates.push((row.get(0)?, Some(document)));
                    }
                }
                let mut added = Vec::new();
                for (rowid, document) in candidates {
                    if scores.get(rowid).is_some() {
                        continue;
                    }
                    let matching = match (&request.filter, document) {
                        (None, _) => true,
                        (Some(filter), Some(document)) => filter.matches(&document, settings),
                        (Some(filter), None) => self
                            .by_rowid(&[rowid])?
                            .iter()
                            .all(|document| filter.matches(document, settings)),
                    };
                    if matching {
                        added.push(rowid);
                    }
                }
                let all: BTreeSet<String> = matches.words.union(&extra).cloned().collect();
                let within = |rowid: i64| scores.get(rowid).is_some() || added.contains(&rowid);
                let mut borrowed = borrowed.into_iter();
                let mut lists = Vec::with_capacity(all.len());
                for word in &all {
                    lists.push(match matches.words.iter().position(|w| w == word) {
                        Some(at) => std::mem::take(&mut matches.lists[at]),
                        // The extra words come in the order of their lists.
                        None => match borrowed.next() {
                            Some(mut list) => {
                                list.retain(|(rowid, _)| within(*rowid));
                                list
                            }
                            None => list(word, &within)?,
                        },
                    });
                }
                matches.words = all;
                matches.lists = lists;
                // A borrowed document stays a match even if postings list none of its
                // words, as the scan keeps it.
                scores = matches.scores(scores.len() + added.len(), &added);
            }
        }
        // Past `match_limit`, the scan keeps the first matches in ranking order and counts
        // only those, so the total, the facets and the pages do too.
        let cap = request.match_limit.clamp(1, 100_000);
        let exact = scores.len() <= cap;
        let total = scores.len().min(cap);
        let mut facets = BTreeMap::new();
        if !request.facets.is_empty() {
            let matching = tally::Matches::new(if exact {
                scores.rowids()
            } else {
                self.kept(&scores, &matches.identifiers, text, cap)?
            });
            for key in &request.facets {
                let Some(buckets) = self.facet(key, settings, Some(&matching))? else {
                    return Ok(None);
                };
                facets.insert(key.clone(), buckets);
            }
        }
        let wanted = request.offset.saturating_add(request.limit).min(cap);
        let page: Vec<i64> = self
            .top(&scores, &matches.identifiers, text, (wanted, true))?
            .into_iter()
            .skip(request.offset)
            .collect();
        let hits = self.by_rowid(&page)?;
        let highlights = if request.highlight {
            hits.iter()
                .map(|doc| (doc.id.clone(), offsets(&doc.text, &matches.words, prefixes)))
                .collect()
        } else {
            BTreeMap::new()
        };
        #[cfg(test)]
        ANSWERED.with(|count| {
            let [all, questions] = count.get();
            count.set([all + 1, questions + usize::from(borrowing)]);
        });
        #[cfg(not(test))]
        let _ = borrowing;
        Ok(Some(SearchPage {
            generation: self.generation,
            total,
            hits,
            facets,
            aggregations: BTreeMap::new(),
            highlights,
            next_cursor: None,
            exact,
            limit_reason: (!exact).then(|| "match_limit".to_owned()),
            total_groups: None,
            inner_hits: BTreeMap::new(),
            nested_facets: BTreeMap::new(),
        }))
    }

    /// The row IDs of the first `cap` matches in ranking order, as [`Self::top`] orders them,
    /// but in no order: IDs are read only for the matches tied at the cut.
    fn kept(
        &self,
        scores: &Scores,
        identifiers: &BTreeMap<i64, Document>,
        text: &str,
        cap: usize,
    ) -> Result<Vec<i64>> {
        let first = identified_by(identifiers, text);
        let need = cap.saturating_sub(first.len());
        let Some(edge) = scores.edge(need, &first) else {
            // Only a tiny limit gets here.
            return self.top(scores, identifiers, text, (cap, true));
        };
        let mut kept = first.clone();
        let mut tied = Vec::new();
        scores.each(|rowid, score| {
            if score >= edge && !first.contains(&rowid) {
                if score > edge {
                    kept.push(rowid);
                } else {
                    tied.push(rowid);
                }
            }
        });
        let mut ids = self
            .db
            .prepare_cached("SELECT id FROM loci_documents WHERE rowid=?1")?;
        let mut tied = tied
            .into_iter()
            .map(|rowid| Ok((ids.query_row([rowid], |r| r.get(0))?, rowid)))
            .collect::<Result<Vec<(String, i64)>>>()?;
        tied.sort_unstable();
        let left = cap - kept.len();
        kept.extend(tied.into_iter().take(left).map(|(_, rowid)| rowid));
        Ok(kept)
    }

    /// The row IDs of the first `wanted` matches in ranking order: ID or SKU matches first
    /// when `identifiers_first`, then by score, then by document ID. IDs are read only for
    /// the matches scoring at least the last wanted score, the ones a tie can reorder.
    fn top(
        &self,
        scores: &Scores,
        identifiers: &BTreeMap<i64, Document>,
        text: &str,
        (wanted, identifiers_first): (usize, bool),
    ) -> Result<Vec<i64>> {
        if wanted == 0 {
            return Ok(Vec::new());
        }
        let first = if identifiers_first {
            identified_by(identifiers, text)
        } else {
            Vec::new()
        };
        let need = wanted.saturating_sub(first.len());
        let mut rest: Vec<(f64, i64)> = Vec::new();
        if need > 0 {
            let edge = scores.edge(need, &first).unwrap_or(0.0);
            scores.each(|rowid, score| {
                if score >= edge && !first.contains(&rowid) {
                    rest.push((score, rowid));
                }
            });
        }
        let mut ids = self
            .db
            .prepare_cached("SELECT id FROM loci_documents WHERE rowid=?1")?;
        let mut ranked = Vec::with_capacity(first.len() + rest.len());
        let candidates = first
            .iter()
            .map(|rowid| (true, scores.get(*rowid).unwrap_or(0.0), *rowid))
            .chain(rest.into_iter().map(|(score, rowid)| (false, score, rowid)));
        for (identifier, score, rowid) in candidates {
            let id: String = ids.query_row([rowid], |r| r.get(0))?;
            ranked.push((identifier, score, id, rowid));
        }
        ranked.sort_by(|a, b| -> Ordering {
            b.0.cmp(&a.0)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        ranked.truncate(wanted);
        Ok(ranked.into_iter().map(|(_, _, _, rowid)| rowid).collect())
    }
}

/// The row IDs of the documents whose ID or SKU is `text`.
fn identified_by(identifiers: &BTreeMap<i64, Document>, text: &str) -> Vec<i64> {
    identifiers
        .iter()
        .filter(|(_, document)| exact_identifier(document, text))
        .map(|(rowid, _)| *rowid)
        .collect()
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

    const WORDS: [&str; 23] = [
        "oak",
        "table",
        "chair",
        "lamp",
        "red",
        "Blue",
        "wood",
        "coffee",
        "sofa",
        "couch",
        "desk",
        "small",
        "Pokémon",
        "pokemon",
        "cafe\u{301}",
        "тёмный",
        "p7",
        "acme",
        "walnut",
        "marble",
        "velvet",
        "drawer",
        "cushion",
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
            // The full-text index skips a title that is not a string, and so does scoring.
            if random.below(10) == 0 {
                fields.insert("title".into(), json!([random.words(2), "r5"]));
            }
            if random.below(3) == 0 {
                fields.insert(
                    "brand".into(),
                    json!(random.pick(&["acme", "oak", "lumen", "r7", "r8"])),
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
            // Rare words exercise the caps; repeated texts give tied scores.
            let mut text = random.words(12);
            for _ in 0..random.below(3) {
                text.push_str(&format!(" r{}", random.below(30)));
            }
            if random.below(4) == 0 {
                text = random
                    .pick(&["oak r1 r2", "red chair r3", "r1 r1 table"])
                    .to_owned();
                for field in ["title", "brand", "tags", "sku"] {
                    fields.remove(field);
                }
            }
            let document = Document {
                id: format!("p{n}"),
                revision: "1".into(),
                text,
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
        let before = ANSWERED.with(|count| count.get());
        for round in 0..3 {
            if round > 0 {
                // Rewrite, retitle and delete some documents, so later rounds search postings
                // the writes kept up to date.
                let mut writes = Vec::new();
                for _ in 0..120 {
                    let n = random.below(400);
                    writes.push(if random.below(4) == 0 {
                        Mutation::Delete {
                            id: format!("p{n}"),
                        }
                    } else {
                        Mutation::Upsert {
                            document: Document {
                                id: format!("p{n}"),
                                revision: format!("{round}-{}", random.below(1_000_000)),
                                text: format!("{} r{}", random.words(8), random.below(30)),
                                fields: [("title".to_owned(), json!(random.words(3)))]
                                    .into_iter()
                                    .collect(),
                                readers: Vec::new(),
                                embed: true,
                            },
                        }
                    });
                }
                catalog.bulk("shop", &writes)?;
            }
            let snapshot = catalog.snapshot("shop")?;
            crate::store::postings::verify(&snapshot.db, "shop")?;
            crate::store::columns::verify(&snapshot.db, "shop")?;
            // The document count kept with the index answers an unfiltered listing's total.
            let everything = SearchRequest::default();
            assert_eq!(
                snapshot.search(&everything, &[])?.total,
                snapshot.search_by_scan(&everything, &[])?.total
            );
            for _ in 0..500 {
                let mut request = json!({
                    "text": format!(
                        "{} r{} {}",
                        random.pick(&WORDS),
                        random.below(30),
                        random.words(2)
                    ),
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
                // A word being typed and misspelled words, alone and together.
                if random.below(3) == 0 {
                    request["prefix"] = json!(true);
                    if random.below(2) == 0 {
                        let mut text = request["text"].as_str().unwrap().trim().to_owned();
                        for _ in 0..random.below(4) {
                            text.pop();
                        }
                        request["text"] = json!(text);
                    }
                }
                if random.below(3) == 0 {
                    request["fuzzy"] = json!(true);
                    let mut text: Vec<char> = request["text"].as_str().unwrap().chars().collect();
                    for _ in 0..random.below(3) {
                        let at = random.below(text.len().max(2) as u64 - 1) as usize;
                        if at + 1 < text.len() {
                            match random.below(3) {
                                0 => text.swap(at, at + 1),
                                1 => drop(text.remove(at)),
                                _ => text.insert(at, 'e'),
                            }
                        }
                    }
                    request["text"] = json!(text.into_iter().collect::<String>());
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
                assert_eq!(fast.limit_reason, scan.limit_reason, "{request:?}");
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
        }
        let after = ANSWERED.with(|count| count.get());
        let [answered, asked] = [0, 1].map(|i| after[i] - before[i]);
        assert!(answered > 700, "the ranked path answered only {answered}");
        assert!(
            asked > 100,
            "the ranked path answered only {asked} questions"
        );
        Ok(())
    }
}
