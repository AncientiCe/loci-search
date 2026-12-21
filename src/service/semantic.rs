use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use loci_search::{
    Embedding, Passage, Query,
    embedding::{LocalEncoder, ModelPack},
    generation,
    index::Engine,
    overlay::Overlay,
    ranking::{SearchConfig, Strategy},
    store::{Catalog, Document, EncodedPassage, Filter, Mutation, PreparedDocument, Snapshot},
};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet, HashSet, VecDeque},
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex, MutexGuard, RwLock, RwLockReadGuard,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use tempfile::TempDir;

/// Milliseconds since `since`, restarting it, for the per-phase `took` of a search response.
fn lap(since: &mut Instant) -> f64 {
    let now = Instant::now();
    let ms = (now - *since).as_secs_f64() * 1000.0;
    *since = now;
    ms
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Budget {
    regions: Option<usize>,
    passages: Option<usize>,
    postings: Option<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    text: String,
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    filter: Option<Filter>,
    #[serde(default)]
    budget: Option<Budget>,
    /// Hybrid search only: re-rank with route scoring over title links
    /// ([`SearchConfig::hybrid_route`]).
    #[serde(default)]
    routes: bool,
}
fn default_limit() -> usize {
    10
}

pub(super) fn validate_settings(settings: &Value) -> Result<()> {
    let fields = settings
        .as_object()
        .context("index settings must be an object")?;
    ensure!(
        fields.keys().all(|key| matches!(
            key.as_str(),
            "model" | "mappings" | "stream" | "default_visibility" | "retrieval_profile"
        )),
        "unsupported index setting"
    );
    let palace = fields.get("retrieval_profile").and_then(Value::as_str) == Some("palace");
    if let Some(profile) = fields.get("retrieval_profile") {
        ensure!(
            profile.as_str() == Some("palace"),
            "retrieval_profile must be palace"
        );
    }
    if let Some(model) = fields.get("model") {
        let name = model.as_str().context("model must be a string")?;
        if name == generation::MODEL_ID {
            ensure!(palace, "minilm-l6-v2-q8 requires retrieval_profile palace");
        } else if palace || name == "lexical" {
            ensure!(!palace, "palace text indexes use minilm-l6-v2-q8");
        } else {
            ModelPack::from_str(name, false).map_err(anyhow::Error::msg)?;
        }
    } else if palace {
        anyhow::bail!("palace text indexes set model to minilm-l6-v2-q8");
    }
    Ok(())
}

/// One reader's view of an index: the last full build and, while one runs, a rebuild flag.
#[derive(Default)]
struct Slot {
    projection: Mutex<Option<Arc<Projection>>>,
    rebuilding: AtomicBool,
}

/// A full build of the passages one reader may search, at one catalog generation. Documents
/// written after it are searched through an [`Overlay`] until a rebuild replaces it.
struct Projection {
    /// A one-off build for an older pinned generation lives in a temporary directory. Every
    /// other build is kept under the data directory, so a restart reopens it instead of
    /// rebuilding the index and graph.
    _workspace: Option<TempDir>,
    db: PathBuf,
    generation: u64,
    passages: usize,
    /// One engine shared by every search of this build. It loads the vectors, graphs and
    /// lexical index once; preparing a strategy takes it mutably, searching does not.
    engine: RwLock<Option<Engine>>,
    /// Whether the title links that route scoring follows are saved beside `db`. The first
    /// routed search builds them; they cover only this projection's eligible passages.
    links: Mutex<bool>,
    /// The overlay for the newest generation searched so far.
    overlay: Mutex<Option<(u64, Arc<Overlay>)>>,
}

impl Projection {
    /// Changed documents since this build, as `snapshot` and its reader see them, or `None`
    /// when the catalog cannot list every change (then only a full build is correct).
    fn overlay(
        &self,
        snapshot: &Snapshot,
        filter: Option<&Filter>,
        principals: &[String],
        manifest: &Embedding,
        encoder: &Mutex<LocalEncoder>,
    ) -> Result<Option<Arc<Overlay>>> {
        let mut cached = lock(&self.overlay)?;
        let reader = |changed: &BTreeSet<String>| -> Result<Vec<Passage>> {
            let documents = snapshot.eligible_among(changed, filter, principals)?;
            let (mut passages, missing) = snapshot.encoded_passages(&documents, manifest)?;
            passages.extend(encode_missing(&documents, &missing, encoder)?);
            Ok(passages)
        };
        match cached.as_ref() {
            Some((generation, overlay)) if *generation == snapshot.generation => {
                return Ok(Some(overlay.clone()));
            }
            // Extend the newest overlay by the generations written since, so each write
            // costs what it changed.
            Some((generation, overlay)) if *generation < snapshot.generation => {
                if let Some(changed) = snapshot.changes_since(*generation)? {
                    let passages = reader(&changed)?;
                    let next = Arc::new(overlay.extend(passages, changed.into_iter().collect())?);
                    *cached = Some((snapshot.generation, next.clone()));
                    return Ok(Some(next));
                }
            }
            _ => {}
        }
        let Some(changed) = snapshot.changes_since(self.generation)? else {
            return Ok(None);
        };
        let passages = reader(&changed)?;
        let overlay = Arc::new(Overlay::new(
            passages,
            changed.into_iter().collect::<HashSet<_>>(),
        )?);
        // A request older than the newest overlay gets its own without replacing it.
        if cached
            .as_ref()
            .is_none_or(|(generation, _)| *generation < snapshot.generation)
        {
            *cached = Some((snapshot.generation, overlay.clone()));
        }
        Ok(Some(overlay))
    }

    /// The shared engine, prepared for `strategy` under `config`. Only the first search that
    /// needs a structure opens or prepares; the rest search side by side.
    fn engine(
        &self,
        strategy: Strategy,
        config: &SearchConfig,
    ) -> Result<RwLockReadGuard<'_, Option<Engine>>> {
        let read = || {
            self.engine
                .read()
                .map_err(|_| anyhow::anyhow!("search engine lock unavailable"))
        };
        {
            let engine = read()?;
            if engine.as_ref().is_some_and(|e| e.ready(strategy, config)) {
                return Ok(engine);
            }
        }
        {
            let mut engine = self
                .engine
                .write()
                .map_err(|_| anyhow::anyhow!("search engine lock unavailable"))?;
            if engine.is_none() {
                *engine = Some(Engine::open(&self.db)?);
            }
            if let Some(engine) = engine.as_mut() {
                engine.prepare(strategy, config)?;
            }
        }
        read()
    }

    /// A rebuild pays off once fresh passages pass 1,000 or 5% of the build.
    fn outgrown_by(&self, overlay: &Overlay) -> bool {
        overlay.passages().max(overlay.removed()) > (self.passages / 20).max(1_000)
    }
}

/// ONNX threads per query encoder. A short query gains little from more, and the pool runs
/// several encoders side by side.
const QUERY_ENCODER_THREADS: usize = 2;

/// Query encoders for one model, opened as concurrent searches need them, up to `cap`. One
/// shared encoder made every concurrent search wait for the others' embeddings.
struct QueryEncoders {
    pack: ModelPack,
    models: PathBuf,
    cap: usize,
    /// Idle encoders and how many are open in all.
    state: Mutex<(Vec<LocalEncoder>, usize)>,
    returned: Condvar,
}

impl QueryEncoders {
    fn new(pack: ModelPack, models: &Path) -> Self {
        let cpus = std::thread::available_parallelism().map_or(4, usize::from);
        Self {
            pack,
            models: models.to_owned(),
            cap: (cpus / 4).clamp(1, 4),
            state: Mutex::default(),
            returned: Condvar::new(),
        }
    }

    /// Embed `text` with an idle encoder, opening one while fewer than `cap` are open and
    /// waiting for one otherwise. Returns the milliseconds spent getting an encoder too.
    fn embed(&self, text: &str) -> Result<(f64, Vec<f32>)> {
        let started = Instant::now();
        let mut encoder = {
            let mut state = lock(&self.state)?;
            loop {
                if let Some(encoder) = state.0.pop() {
                    break encoder;
                }
                if state.1 < self.cap {
                    state.1 += 1;
                    drop(state);
                    match self.pack.open_threads(&self.models, QUERY_ENCODER_THREADS) {
                        Ok(encoder) => break encoder,
                        Err(error) => {
                            lock(&self.state)?.1 -= 1;
                            self.returned.notify_one();
                            return Err(error);
                        }
                    }
                }
                state = self
                    .returned
                    .wait(state)
                    .map_err(|_| anyhow::anyhow!("query encoder pool unavailable"))?;
            }
        };
        let waited = started.elapsed().as_secs_f64() * 1000.0;
        let vector = encoder.embed_query(text);
        lock(&self.state)?.0.push(encoder);
        self.returned.notify_one();
        Ok((waited, vector?))
    }
}

pub(super) struct RegionalService {
    models: PathBuf,
    /// Kept projections: one directory per reader key, holding the newest build's generation.
    projections: PathBuf,
    catalog: Catalog,
    /// Document encoders, used by writes and index builds.
    encoders: Mutex<BTreeMap<String, Arc<Mutex<LocalEncoder>>>>,
    /// Separate query encoders, so a search never waits behind a write's document batch.
    query_encoders: Mutex<BTreeMap<String, Arc<QueryEncoders>>>,
    recent: Mutex<VecDeque<(Vec<u8>, Arc<Slot>)>>,
}

fn lock<T>(m: &Mutex<T>) -> Result<MutexGuard<'_, T>> {
    m.lock()
        .map_err(|_| anyhow::anyhow!("search worker lock unavailable"))
}

impl RegionalService {
    pub(super) fn encode_changes(
        &self,
        pack: ModelPack,
        ops: &[Mutation],
    ) -> Result<Vec<PreparedDocument>> {
        let mut current = BTreeMap::new();
        for op in ops {
            match op {
                Mutation::Upsert { document } => {
                    current.insert(&document.id, document);
                }
                Mutation::Delete { id } => {
                    current.remove(id);
                }
            }
        }
        self.prepare(pack, current.into_values())
    }

    pub(super) fn prepare<'a>(
        &self,
        pack: ModelPack,
        docs: impl IntoIterator<Item = &'a Document>,
    ) -> Result<Vec<PreparedDocument>> {
        let encoder = self.encoder(pack)?;
        let mut enc = lock(&encoder)?;
        docs.into_iter()
            .filter(|doc| doc.embed)
            .map(|doc| {
                let mut passages = Vec::new();
                for batch in spans(&doc.text).chunks(32) {
                    let texts = batch
                        .iter()
                        .map(|&(a, b)| doc.text[a..b].to_owned())
                        .collect::<Vec<_>>();
                    let vectors = enc.embed_documents(&texts)?;
                    ensure!(
                        vectors.len() == batch.len(),
                        "incomplete passage embedding batch"
                    );
                    passages.extend(batch.iter().zip(vectors).map(|(&(a, b), vector)| {
                        EncodedPassage {
                            start: a as u64,
                            end: b as u64,
                            vector,
                        }
                    }));
                }
                Ok(PreparedDocument {
                    id: doc.id.clone(),
                    revision: doc.revision.clone(),
                    passages,
                })
            })
            .collect()
    }
    pub(super) fn new(models: &Path, projections: &Path, catalog: Catalog) -> Result<Self> {
        fs::create_dir_all(projections)?;
        sweep_projections(projections, KEPT_READERS);
        Ok(Self {
            models: models.to_owned(),
            projections: projections.to_owned(),
            catalog,
            encoders: Mutex::default(),
            query_encoders: Mutex::default(),
            recent: Mutex::default(),
        })
    }

    fn encoder(&self, pack: ModelPack) -> Result<Arc<Mutex<LocalEncoder>>> {
        self.open_encoder(&self.encoders, pack)
    }

    fn query_encoders(&self, pack: ModelPack) -> Result<Arc<QueryEncoders>> {
        Ok(lock(&self.query_encoders)?
            .entry(pack.id().to_string())
            .or_insert_with(|| Arc::new(QueryEncoders::new(pack, &self.models)))
            .clone())
    }

    fn open_encoder(
        &self,
        encoders: &Mutex<BTreeMap<String, Arc<Mutex<LocalEncoder>>>>,
        pack: ModelPack,
    ) -> Result<Arc<Mutex<LocalEncoder>>> {
        let mut models = lock(encoders)?;
        if let Some(encoder) = models.get(pack.id()) {
            return Ok(encoder.clone());
        }
        let encoder = Arc::new(Mutex::new(pack.open(&self.models)?));
        models.insert(pack.id().to_string(), encoder.clone());
        Ok(encoder)
    }

    fn slot(&self, key: Vec<u8>) -> Result<Arc<Slot>> {
        let mut recent = lock(&self.recent)?;
        if let Some(i) = recent.iter().position(|(k, _)| *k == key) {
            let entry = recent
                .remove(i)
                .context("projection cache entry disappeared")?;
            let slot = entry.1.clone();
            recent.push_front(entry);
            return Ok(slot);
        }
        let slot = Arc::new(Slot::default());
        recent.push_front((key, slot.clone()));
        let keep = KEPT_READERS.min(recent.len());
        for (evicted, _) in recent.split_off(keep) {
            // Best effort: on Windows a search still reading it keeps the files open, and the
            // startup sweep removes the directory later.
            let _ = fs::remove_dir_all(self.projections.join(loci_hex(&evicted)));
        }
        Ok(slot)
    }

    /// Rebuild `slot`'s projection from a fresh snapshot on another thread, unless one is
    /// already running, and swap it in when it is ready. Searches keep using the old build and
    /// its overlay meanwhile. The new build's hybrid graph is prepared before the swap.
    #[allow(clippy::too_many_arguments)]
    fn rebuild_in_background(
        &self,
        name: &str,
        slot: &Arc<Slot>,
        filter: Option<&Filter>,
        principals: &[String],
        manifest: &Embedding,
        encoder: &Arc<Mutex<LocalEncoder>>,
        palace: bool,
        kept: &Path,
    ) {
        if slot.rebuilding.swap(true, Ordering::AcqRel) {
            return;
        }
        let catalog = self.catalog.clone();
        let (name, slot, filter, principals, manifest, encoder, kept) = (
            name.to_owned(),
            slot.clone(),
            filter.cloned(),
            principals.to_vec(),
            manifest.clone(),
            encoder.clone(),
            kept.to_owned(),
        );
        std::thread::spawn(move || {
            let outcome = (|| -> Result<()> {
                let snapshot = catalog.snapshot(&name)?;
                let Some(built) = project(
                    &snapshot,
                    filter.as_ref(),
                    &principals,
                    &manifest,
                    &encoder,
                    palace,
                    Some(&kept),
                )?
                else {
                    return Ok(());
                };
                drop(snapshot);
                let mut engine = Engine::open(&built.db)?;
                engine.prepare(Strategy::Hybrid, &SearchConfig::hybrid(10))?;
                *built
                    .engine
                    .write()
                    .map_err(|_| anyhow::anyhow!("search engine lock unavailable"))? = Some(engine);
                let mut entry = lock(&slot.projection)?;
                if entry
                    .as_ref()
                    .is_none_or(|current| current.generation < built.generation)
                {
                    *entry = Some(Arc::new(built));
                }
                Ok(())
            })();
            if let Err(error) = outcome {
                eprintln!("background rebuild of {name} failed: {error:#}");
            }
            slot.rebuilding.store(false, Ordering::Release);
        });
    }

    pub(super) fn search(
        &self,
        name: &str,
        snapshot: &Snapshot,
        body: Value,
        principals: &[String],
        strategy: Strategy,
        pinned: bool,
    ) -> Result<Value> {
        let mut clock = Instant::now();
        let settings = snapshot.settings()?;
        let req: Request = serde_json::from_value(body)?;
        ensure!(
            strategy == Strategy::Regional || req.budget.is_none(),
            "budget applies to regional search; send \"mode\": \"regional\" with it"
        );
        ensure!(
            strategy == Strategy::Hybrid || !req.routes,
            "routes apply to hybrid search"
        );
        let budget = req.budget.unwrap_or_default();
        ensure!(
            !req.text.trim().is_empty() && req.text.len() <= 16_384,
            "text must contain 1–16384 bytes"
        );
        ensure!(
            (1..=200).contains(&req.limit),
            "semantic search limit must be 1–200"
        );
        let count = budget.passages.unwrap_or(6000);
        let regions = budget.regions.unwrap_or(12);
        let postings = budget.postings.unwrap_or(60_000);
        ensure!(
            (2..=12000).contains(&count)
                && (1..=64).contains(&regions)
                && (1..=120000).contains(&postings),
            "regional work budget outside supported bounds"
        );
        let model = settings
            .get("model")
            .and_then(Value::as_str)
            .context("semantic search needs an index with a local model")?;
        let pack = ModelPack::from_str(model, false).map_err(anyhow::Error::msg)?;
        // The topology itself contains landmark IDs. Build only from eligible documents so
        // a route, candidate ID, or explanation cannot disclose a different reader's data.
        let profile = settings
            .get("retrieval_profile")
            .and_then(|value| value.as_str())
            .unwrap_or("");
        // A projection is built once per reader and filter and then kept current through
        // overlays, so the key leaves out the generation.
        let key = serde_json::to_vec(&(name, model, profile, principals, &req.filter))?;
        let key = Sha256::digest(key).to_vec();
        let kept = self.projections.join(loci_hex(&key));
        let slot = self.slot(key)?;
        let cached = {
            let mut entry = lock(&slot.projection)?;
            if entry.is_none() {
                // First search for this reader since the service started: reopen the build a
                // previous run kept, and let the overlay catch up on later writes.
                *entry = load_kept(&kept, snapshot.generation).map(Arc::new);
            }
            entry.clone()
        };
        // A background rebuild may finish after this request took its snapshot. Unless the
        // request asked for that generation, search from a fresh snapshot rather than
        // rebuilding for the older one.
        let fresh;
        let snapshot = match &cached {
            Some(projection) if projection.generation > snapshot.generation && !pinned => {
                fresh = self.catalog.snapshot(name)?;
                &fresh
            }
            _ => snapshot,
        };
        let encoder = self.encoder(pack)?;
        let manifest = pack.manifest();
        let palace = profile == "palace";
        let filter = req.filter.as_ref();
        let full = |snapshot: &Snapshot, keep: bool| -> Result<Option<Projection>> {
            project(
                snapshot,
                filter,
                principals,
                &manifest,
                &encoder,
                palace,
                keep.then_some(kept.as_path()),
            )
        };
        let empty = || json!({"generation":snapshot.generation,"strategy":"regional","hits":[],"expanded":[],"work":{},"stop_reason":"empty_eligible_set"});
        let mut overlay = None;
        let projection = match cached {
            // A request pinned to an older generation than the build gets a one-off build.
            Some(projection) if projection.generation > snapshot.generation => {
                match full(snapshot, false)? {
                    Some(projection) => Arc::new(projection),
                    None => return Ok(empty()),
                }
            }
            Some(projection) => {
                if projection.generation < snapshot.generation {
                    overlay =
                        projection.overlay(snapshot, filter, principals, &manifest, &encoder)?;
                }
                if projection.generation < snapshot.generation && overlay.is_none() {
                    // The catalog could not list every change since the build.
                    let Some(rebuilt) = full(snapshot, true)? else {
                        return Ok(empty());
                    };
                    let rebuilt = Arc::new(rebuilt);
                    *lock(&slot.projection)? = Some(rebuilt.clone());
                    rebuilt
                } else {
                    if overlay.as_ref().is_some_and(|o| projection.outgrown_by(o)) {
                        self.rebuild_in_background(
                            name, &slot, filter, principals, &manifest, &encoder, palace, &kept,
                        );
                    }
                    projection
                }
            }
            None => {
                let Some(built) = full(snapshot, true)? else {
                    return Ok(empty());
                };
                let built = Arc::new(built);
                *lock(&slot.projection)? = Some(built.clone());
                built
            }
        };
        let projection_ms = lap(&mut clock);
        let (embed_wait_ms, vector) = self.query_encoders(pack)?.embed(&req.text)?;
        let embed_ms = lap(&mut clock) - embed_wait_ms;
        let query = Query {
            id: "http".into(),
            text: req.text.clone(),
            embedding: manifest.clone(),
            vector,
            group: "general".into(),
            judgments: BTreeMap::new(),
            required: vec![],
        };
        let config = if strategy == Strategy::Regional {
            let rescue = (count / 4).clamp(1, 40);
            SearchConfig {
                limit: req.limit,
                depth: req.limit.max(40),
                max_regions: regions,
                max_chunks: count - rescue,
                max_postings: postings,
                rescue,
                rescue_max_scored: Some(rescue),
                ..Default::default()
            }
        } else if req.routes {
            SearchConfig::hybrid_route(req.limit)
        } else {
            SearchConfig::hybrid(req.limit)
        };
        if req.routes {
            let mut built = lock(&projection.links)?;
            if !*built {
                // Spans of one document share its `title` field; their first lines are not titles.
                Engine::open(&projection.db)?.build_links_with(false)?;
                *built = true;
            }
        }
        let engine = projection.engine(strategy, &config)?;
        let engine = engine
            .as_ref()
            .context("search engine missing after prepare")?;
        let engine_ms = lap(&mut clock);
        let result = match &overlay {
            Some(overlay) => engine.search_overlay(&query, strategy, &config, overlay)?,
            None => engine.search_prepared(&query, strategy, &config)?,
        };
        let search_ms = lap(&mut clock);
        let mut response = serde_json::to_value(result)?;
        response["generation"] = json!(snapshot.generation);
        // Server time per phase: projection (cache lookup, overlay or build), waiting for and
        // running the query encoder, taking a reader (open + prepare), and the search itself.
        response["took"] = json!({
            "projection_ms": projection_ms,
            "embed_wait_ms": embed_wait_ms,
            "embed_ms": embed_ms,
            "engine_ms": engine_ms,
            "search_ms": search_ms,
            "overlay_passages": overlay.as_ref().map_or(0, |o| o.passages()),
        });
        Ok(response)
    }
}

/// Embed the passages of `documents` that have no stored vectors.
fn encode<'a>(
    documents: impl Iterator<Item = &'a Document>,
    encoder: &mut LocalEncoder,
) -> Result<Vec<Passage>> {
    let mut passages = Vec::new();
    for d in documents {
        for (start, end) in spans(&d.text) {
            passages.push(Passage {
                id: format!("{}:{start}", d.id),
                document: d.id.clone(),
                revision: d.revision.clone(),
                start: start as u64,
                end: end as u64,
                text: d.text[start..end].to_owned(),
                metadata: d.fields.clone(),
                vector: vec![],
            });
        }
    }
    for batch in passages.chunks_mut(32) {
        let texts = batch.iter().map(|p| p.text.clone()).collect::<Vec<_>>();
        let vectors = encoder.embed_documents(&texts)?;
        ensure!(
            vectors.len() == batch.len(),
            "incomplete passage embedding batch"
        );
        for (passage, vector) in batch.iter_mut().zip(vectors) {
            passage.vector = vector;
        }
    }
    Ok(passages)
}

/// Embed the `missing` documents. Writes store their vectors, so this is usually empty, and
/// then the document encoder, which a write holds while it embeds, is never waited on.
fn encode_missing(
    documents: &[Document],
    missing: &[usize],
    encoder: &Mutex<LocalEncoder>,
) -> Result<Vec<Passage>> {
    with_encoder(!missing.is_empty(), encoder, |guard| {
        encode(missing.iter().map(|&i| &documents[i]), guard)
    })
}

fn with_encoder<T, R: Default>(
    needed: bool,
    encoder: &Mutex<T>,
    run: impl FnOnce(&mut T) -> Result<R>,
) -> Result<R> {
    if !needed {
        return Ok(R::default());
    }
    run(&mut *lock(encoder)?)
}

/// Build a projection of every passage `principals` may read at `snapshot`, or `None` when
/// none has text. Only embedding holds the encoder lock, so searches keep embedding queries
/// while the index and graph build.
///
/// With `keep`, the build and its hybrid graph are written to a staging directory inside it
/// and renamed into place complete, then older generations there are removed.
fn project(
    snapshot: &Snapshot,
    filter: Option<&Filter>,
    principals: &[String],
    embedding: &Embedding,
    encoder: &Mutex<LocalEncoder>,
    palace: bool,
    keep: Option<&Path>,
) -> Result<Option<Projection>> {
    let documents = snapshot.eligible(filter, principals)?;
    if documents.iter().all(|d| d.text.trim().is_empty()) {
        return Ok(None);
    }
    let (mut passages, missing) = snapshot.encoded_passages(&documents, embedding)?;
    passages.extend(encode_missing(&documents, &missing, encoder)?);
    let count = passages.len();
    let profile = palace.then_some(loci_search::index::RetrievalProfile::Palace);
    let projection = |workspace: Option<TempDir>, db: PathBuf| Projection {
        _workspace: workspace,
        db,
        generation: snapshot.generation,
        passages: count,
        engine: RwLock::default(),
        links: Mutex::default(),
        overlay: Mutex::default(),
    };
    let Some(kept) = keep else {
        let workspace = tempfile::tempdir()?;
        let db = workspace.path().join(PROJECTION_DB);
        loci_search::index::ingest_compact_with_profile(
            &db,
            passages,
            embedding.clone(),
            64,
            profile,
        )?;
        return Ok(Some(projection(Some(workspace), db)));
    };
    fs::create_dir_all(kept)?;
    let staging = tempfile::Builder::new()
        .prefix(STAGING_PREFIX)
        .tempdir_in(kept)?;
    let db = staging.path().join(PROJECTION_DB);
    loci_search::index::ingest_compact_with_profile(&db, passages, embedding.clone(), 64, profile)?;
    Engine::open(&db)?.build_dense_graph()?;
    fs::write(
        staging.path().join(PROJECTION_META),
        serde_json::to_vec(&KeptMeta {
            version: env!("CARGO_PKG_VERSION").into(),
            generation: snapshot.generation,
            passages: count,
        })?,
    )?;
    let target = kept.join(generation_dir(snapshot.generation));
    if target.is_dir() {
        // Another build of this generation for the same reader finished first.
        drop(staging);
    } else {
        fs::rename(staging.keep(), &target)?;
    }
    for entry in fs::read_dir(kept)?.flatten() {
        let path = entry.path();
        if path != target && parse_generation(&path).is_some() {
            let _ = fs::remove_dir_all(&path);
        }
    }
    Ok(Some(projection(None, target.join(PROJECTION_DB))))
}

/// Readers whose projections stay on disk and in memory.
const KEPT_READERS: usize = 4;
const PROJECTION_DB: &str = "regional.sqlite";
const PROJECTION_META: &str = "projection.json";
const STAGING_PREFIX: &str = ".staging-";

#[derive(serde::Serialize, Deserialize)]
struct KeptMeta {
    /// The Loci version that wrote it. Another version rebuilds rather than trust the format.
    version: String,
    generation: u64,
    passages: usize,
}

fn generation_dir(generation: u64) -> String {
    format!("g{generation:020}")
}

fn parse_generation(path: &Path) -> Option<u64> {
    path.file_name()?.to_str()?.strip_prefix('g')?.parse().ok()
}

fn loci_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The newest complete build kept in `kept` at or before `generation`, written by this
/// version of Loci. Anything unreadable is ignored and rebuilt.
fn load_kept(kept: &Path, generation: u64) -> Option<Projection> {
    let newest = fs::read_dir(kept)
        .ok()?
        .flatten()
        .filter_map(|entry| Some((parse_generation(&entry.path())?, entry.path())))
        .filter(|(g, _)| *g <= generation)
        .max_by_key(|(g, _)| *g)?;
    let meta: KeptMeta =
        serde_json::from_slice(&fs::read(newest.1.join(PROJECTION_META)).ok()?).ok()?;
    let db = newest.1.join(PROJECTION_DB);
    if meta.version != env!("CARGO_PKG_VERSION") || meta.generation != newest.0 || !db.is_file() {
        return None;
    }
    Some(Projection {
        _workspace: None,
        db,
        generation: meta.generation,
        passages: meta.passages,
        engine: RwLock::default(),
        links: Mutex::default(),
        overlay: Mutex::default(),
    })
}

/// At startup: drop unfinished staging directories and builds from other Loci versions, and
/// keep only the `readers` most recently used reader directories.
fn sweep_projections(root: &Path, readers: usize) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut kept = Vec::new();
    for reader in entries.flatten().map(|entry| entry.path()) {
        let Ok(builds) = fs::read_dir(&reader) else {
            continue;
        };
        let mut newest = None;
        for build in builds.flatten().map(|entry| entry.path()) {
            let current = parse_generation(&build).is_some()
                && fs::read(build.join(PROJECTION_META))
                    .ok()
                    .and_then(|bytes| serde_json::from_slice::<KeptMeta>(&bytes).ok())
                    .is_some_and(|meta| meta.version == env!("CARGO_PKG_VERSION"));
            if current {
                let modified = fs::metadata(&build).and_then(|m| m.modified()).ok();
                newest = newest.max(modified);
            } else {
                let _ = fs::remove_dir_all(&build);
            }
        }
        match newest {
            Some(modified) => kept.push((modified, reader)),
            None => {
                let _ = fs::remove_dir_all(&reader);
            }
        }
    }
    kept.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    for (_, reader) in kept.into_iter().skip(readers) {
        let _ = fs::remove_dir_all(reader);
    }
}

fn spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let rest = &text[start..];
        let hard = rest.char_indices().nth(320).map_or(rest.len(), |(i, _)| i);
        let slice = &rest[..hard];
        let end = if hard == rest.len() {
            hard
        } else {
            slice
                .char_indices()
                .rev()
                .find(|(i, c)| *i > hard / 2 && c.is_whitespace())
                .map_or(hard, |(i, c)| i + c.len_utf8())
        };
        if !rest[..end].trim().is_empty() {
            spans.push((start, start + end));
        }
        start += end;
    }
    spans
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nothing_to_embed_never_waits_for_an_encoder_a_write_holds() {
        let encoder = Arc::new(Mutex::new(()));
        let held = encoder.lock().unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        let shared = encoder.clone();
        std::thread::spawn(move || {
            let result = with_encoder(false, &shared, |_| -> Result<Vec<Passage>> {
                unreachable!("nothing to embed")
            });
            sender
                .send(result.map(|passages| passages.len()).ok())
                .unwrap();
        });
        let finished = receiver.recv_timeout(std::time::Duration::from_secs(5));
        drop(held);
        assert_eq!(finished.unwrap(), Some(0));
    }
    #[test]
    fn startup_sweep_keeps_current_builds_and_drops_the_rest() {
        let root = tempfile::tempdir().unwrap();
        let build = |reader: &str, name: &str, version: &str| {
            let dir = root.path().join(reader).join(name);
            fs::create_dir_all(&dir).unwrap();
            let meta = KeptMeta {
                version: version.into(),
                generation: parse_generation(&dir).unwrap_or(0),
                passages: 1,
            };
            fs::write(
                dir.join(PROJECTION_META),
                serde_json::to_vec(&meta).unwrap(),
            )
            .unwrap();
            fs::write(dir.join(PROJECTION_DB), b"").unwrap();
            dir
        };
        let current = build("aa", &generation_dir(7), env!("CARGO_PKG_VERSION"));
        let staging = build("aa", ".staging-x", env!("CARGO_PKG_VERSION"));
        let old_version = build("bb", &generation_dir(3), "0.0.1");
        sweep_projections(root.path(), 4);
        assert!(current.is_dir());
        assert!(!staging.exists(), "an unfinished staging build is removed");
        assert!(
            !old_version.parent().unwrap().exists(),
            "another version's reader is removed"
        );
        assert!(load_kept(current.parent().unwrap(), 7).is_some());
        assert!(
            load_kept(current.parent().unwrap(), 6).is_none(),
            "never newer than the catalog"
        );
    }

    #[test]
    fn spans_preserve_utf8_source_offsets() {
        let text = "βeta résumé ".repeat(130);
        let pieces = spans(&text);
        assert!(pieces.len() > 1);
        assert_eq!(
            pieces.iter().map(|&(a, b)| &text[a..b]).collect::<String>(),
            text
        );
    }
}
