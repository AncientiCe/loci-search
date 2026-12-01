//! Palace scorer at LongMemEval-M scale: the same questions answered by
//! exhaustive Palace scoring, by global and hybrid candidate lists, and by
//! regional (loci) candidates at several budgets. Every strategy hands its
//! candidates to the same Palace scorer, so only the candidate set differs.
//!
//! ```text
//! cargo build --release --manifest-path encoder/minilm-rc11/Cargo.toml
//! cargo run --release --example palace_scale -- check-chunks <s_cleaned.json> <s_exchange_dump.jsonl>
//! cargo run --release --example palace_scale -- embed <m_cleaned.json> --cache <vectors.bin>
//! cargo run --release --example palace_scale -- run <m_cleaned.json> --cache <vectors.bin> --out <dir>
//! cargo run --release --example palace_scale -- summarize <dir>/results.jsonl
//! ```
//!
//! `run --pooled --every K --limit N` puts every distinct haystack session of
//! N scored questions (every Kth) into one index and asks each of them against
//! the whole pool.
//!
//! A `.jsonl` questions file is read as canonical BEAM (palace-rs
//! `tools/beam-convert` output). Every question of a BEAM conversation shares
//! one haystack, indexed once, and each answer is also scored on the evidence
//! turns BEAM cites, as palace-rs `evidence::score_turns` does.

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use loci_search::{
    Embedding, Passage, Query,
    index::{Engine, RetrievalProfile, ingest_compact_with_profile},
    palace::{self, MiniLm},
    ranking::{SearchConfig, SearchResult, Strategy},
};
use serde::Deserialize;
use serde::de::{SeqAccess, Visitor};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Palace-rs LongMemEval-M exchange baseline (2026-11-29, 470 questions).
const BASELINE: [(&str, usize); 5] = [
    ("any@1", 345),
    ("any@5", 432),
    ("any@10", 446),
    ("all@5", 343),
    ("all@10", 381),
];
/// Palace-rs BEAM 1M exchange baseline (2026-11-29, 625 scored questions):
/// sessions, then evidence turns among the top 5 and 10 drawers.
const BEAM_BASELINE: [(&str, usize); 7] = [
    ("any@1", 394),
    ("any@5", 585),
    ("all@5", 443),
    ("turn any@5", 357),
    ("turn all@5", 76),
    ("turn any@10", 404),
    ("turn all@10", 98),
];
/// BEAM questions carry no date. palace-rs asks them at the wall clock and
/// files drawers at ingest time; one fixed instant gives the same uniform
/// recency and keeps runs repeatable.
const BEAM_NOW: &str = "2026-12-01T00:00:00Z";
const HITS: usize = 100;
const LEAF_SIZE: usize = 64;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Rebuild exchange chunks from LongMemEval-S and compare them with a palace-rs dump.
    CheckChunks {
        questions: PathBuf,
        dump: PathBuf,
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
    /// Embed every chunk and question that the vector cache does not hold yet.
    Embed {
        questions: PathBuf,
        #[arg(long)]
        cache: PathBuf,
        #[arg(long, default_value_t = 12)]
        workers: usize,
    },
    /// Answer every question with every strategy and append one JSON line per question.
    Run {
        questions: PathBuf,
        #[arg(long)]
        cache: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// One index over all distinct sessions instead of one index per question.
        #[arg(long)]
        pooled: bool,
        /// Stop after this many questions (smoke runs).
        #[arg(long)]
        limit: Option<usize>,
        /// Ask only every Nth scored question, so a pooled sample spans the question types.
        #[arg(long, default_value_t = 1)]
        every: usize,
    },
    /// Aggregate a results file into recall, latency, work, and miss-ledger tables.
    Summarize { results: PathBuf },
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::CheckChunks {
            questions,
            dump,
            limit,
        } => check_chunks(&questions, &dump, limit),
        Command::Embed {
            questions,
            cache,
            workers,
        } => embed(&questions, &cache, workers),
        Command::Run {
            questions,
            cache,
            out,
            pooled,
            limit,
            every,
        } => run(&questions, &cache, &out, pooled, limit, every.max(1)),
        Command::Summarize { results } => summarize(&results),
    }
}

#[derive(Deserialize)]
struct Question {
    question_id: String,
    question_type: String,
    question: String,
    question_date: String,
    #[serde(default)]
    answer_session_ids: Vec<String>,
    #[serde(default)]
    haystack_session_ids: Vec<String>,
    #[serde(default)]
    haystack_dates: Vec<String>,
    #[serde(default)]
    haystack_sessions: Vec<Vec<Turn>>,
    /// BEAM: the conversation whose sessions every question of it shares.
    #[serde(default)]
    conversation_id: Option<String>,
    /// BEAM: the room palace-rs files the shared haystack under, the type of
    /// the conversation's first question, because it ingests once per conversation.
    #[serde(default)]
    room: Option<String>,
    /// BEAM: the turns cited as evidence, as (session id, text).
    #[serde(default)]
    evidence: Vec<(String, String)>,
}

/// One canonical BEAM line, as palace-rs `tools/beam-convert` writes it.
#[derive(Deserialize)]
struct BeamRow {
    question_id: String,
    question_type: String,
    question: String,
    conversation_id: String,
    sessions: Vec<BeamText>,
    answer_session_ids: Vec<String>,
    #[serde(default)]
    answer_turns: Vec<BeamText>,
}

#[derive(Deserialize)]
struct BeamText {
    session_id: String,
    content: String,
}

/// palace-rs `turns_from_content`: "user: " and "assistant: " lines start
/// turns, other lines continue the turn before them.
fn turns_from_content(content: &str) -> Option<Vec<Turn>> {
    let mut turns: Vec<Turn> = Vec::new();
    for line in content.lines() {
        let start = ["user", "assistant"].into_iter().find_map(|role| {
            line.strip_prefix(role)
                .and_then(|rest| rest.strip_prefix(": "))
                .map(|rest| (role, rest))
        });
        match (start, turns.last_mut()) {
            (Some((role, rest)), _) => turns.push(Turn {
                content: rest.to_string(),
                role: role.to_string(),
            }),
            (None, Some(turn)) => {
                turn.content.push('\n');
                turn.content.push_str(line);
            }
            (None, None) => return None,
        }
    }
    (!turns.is_empty()).then_some(turns)
}

fn beam_question(row: BeamRow, room: String) -> Result<Question> {
    let mut ids = Vec::new();
    let mut sessions = Vec::new();
    for session in row.sessions {
        let turns = turns_from_content(&session.content).with_context(|| {
            format!(
                "{} {} does not start with a role line",
                row.question_id, session.session_id
            )
        })?;
        ids.push(session.session_id);
        sessions.push(turns);
    }
    Ok(Question {
        question_id: row.question_id,
        question_type: row.question_type,
        question: row.question,
        question_date: String::new(),
        answer_session_ids: row.answer_session_ids,
        haystack_session_ids: ids,
        haystack_dates: Vec::new(),
        haystack_sessions: sessions,
        conversation_id: Some(row.conversation_id),
        room: Some(room),
        evidence: row
            .answer_turns
            .into_iter()
            .map(|turn| (turn.session_id, turn.content))
            .collect(),
    })
}

/// palace-rs `evidence::turn_held`: a turn under five words must appear in
/// order; a longer one needs half its five-word runs (at most 20) in the drawer.
fn turn_held(turn: &str, drawer: &str) -> bool {
    let words = |text: &str| {
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|word| !word.is_empty())
            .map(str::to_lowercase)
            .collect::<Vec<_>>()
    };
    let turn_words = words(turn);
    let drawer_words = words(drawer);
    if turn_words.is_empty() {
        return false;
    }
    if turn_words.len() < 5 {
        return drawer_words
            .windows(turn_words.len())
            .any(|window| window == turn_words.as_slice());
    }
    let wanted = turn_words.windows(5).collect::<HashSet<_>>();
    let have = drawer_words.windows(5).collect::<HashSet<_>>();
    let need = wanted.len().div_ceil(2).min(20);
    wanted.iter().filter(|gram| have.contains(*gram)).count() >= need
}

/// Field order matters: palace-rs serializes `content` before `role`.
#[derive(Deserialize, serde::Serialize)]
struct Turn {
    content: String,
    role: String,
}

impl Question {
    /// Palace-rs skips abstention questions and questions without a gold session.
    fn scored(&self) -> bool {
        !self.question_id.ends_with("_abs") && !self.answer_session_ids.is_empty()
    }

    /// Haystack sessions with their dates and exchange chunks. palace-rs keys a
    /// drawer by lowercased session id and chunk index, so a session listed twice
    /// overwrites the chunk slots it shares with the earlier copy and keeps the rest.
    fn sessions(&self) -> Vec<Session> {
        let mut sessions: Vec<Session> = Vec::new();
        let mut slots = HashMap::new();
        for (index, (id, turns)) in self
            .haystack_session_ids
            .iter()
            .zip(&self.haystack_sessions)
            .enumerate()
        {
            let created_at = self
                .haystack_dates
                .get(index)
                .and_then(|date| palace::parse_dataset_timestamp(date))
                .map(|stamp| stamp.to_string())
                .unwrap_or_default();
            let chunks = palace::chunk_exchanges(&session_text(turns))
                .into_iter()
                .map(|(text, _)| text)
                .collect::<Vec<_>>();
            match slots.get(&id.to_lowercase()) {
                Some(&slot) => {
                    let session: &mut Session = &mut sessions[slot];
                    for (position, text) in chunks.into_iter().enumerate() {
                        if position < session.chunks.len() {
                            session.chunks[position] = text;
                        } else {
                            session.chunks.push(text);
                        }
                    }
                    session.id = id.clone();
                    session.created_at = created_at;
                }
                None => {
                    slots.insert(id.to_lowercase(), sessions.len());
                    sessions.push(Session {
                        id: id.clone(),
                        created_at,
                        chunks,
                    });
                }
            }
        }
        sessions
    }

    /// The room palace-rs files this question's drawers under.
    fn room(&self) -> &str {
        self.room.as_deref().unwrap_or(&self.question_type)
    }

    /// What names the haystack: one per BEAM conversation, one per LongMemEval question.
    fn haystack(&self) -> &str {
        self.conversation_id.as_deref().unwrap_or(&self.question_id)
    }

    fn now(&self) -> Result<String> {
        if self.question_date.is_empty() && self.conversation_id.is_some() {
            return Ok(BEAM_NOW.to_string());
        }
        palace::parse_dataset_timestamp(&self.question_date)
            .map(|stamp| stamp.to_string())
            .with_context(|| format!("unparsed question date {}", self.question_date))
    }
}

struct Session {
    id: String,
    created_at: String,
    chunks: Vec<String>,
}

/// The transcript palace-rs mines: each user turn quoted with `> ` on the line
/// before its reply, and a blank line after each reply.
/// palace-rs `normalize::try_claude_ai_json` on the session written as compact
/// JSON: fewer than two non-empty messages is not a chat and stays raw JSON.
fn session_text(turns: &[Turn]) -> String {
    let messages = turns
        .iter()
        .filter_map(|turn| {
            let text = turn.content.trim();
            let role = match turn.role.as_str() {
                "user" | "human" => "user",
                "assistant" | "ai" => "assistant",
                _ => return None,
            };
            (!text.is_empty()).then_some((role, text))
        })
        .collect::<Vec<_>>();
    if messages.len() < 2 {
        return serde_json::to_string(turns).unwrap_or_default();
    }
    // palace-rs `normalize::messages_to_transcript`.
    let mut lines = Vec::new();
    let mut index = 0;
    while index < messages.len() {
        let (role, text) = messages[index];
        if role == "user" {
            let (first, rest) = text.split_once('\n').unwrap_or((text, ""));
            lines.push(format!("> {first}"));
            if !rest.is_empty() {
                lines.push(escape_turn_markers(rest));
            }
            if index + 1 < messages.len() && messages[index + 1].0 == "assistant" {
                lines.push(escape_turn_markers(messages[index + 1].1));
                index += 2;
            } else {
                index += 1;
            }
        } else {
            lines.push(escape_turn_markers(text));
            index += 1;
        }
        lines.push(String::new());
    }
    lines.join("\n")
}

/// A leading `>` inside a message is escaped so it does not start a user turn.
fn escape_turn_markers(text: &str) -> String {
    text.lines()
        .map(|line| {
            let body = line.trim_start();
            if body.starts_with('>') {
                format!("{}\\{body}", &line[..line.len() - body.len()])
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn for_each_question(path: &Path, mut visit: impl FnMut(Question) -> Result<bool>) -> Result<()> {
    if path
        .extension()
        .is_some_and(|extension| extension == "jsonl")
    {
        let reader = BufReader::with_capacity(1 << 22, File::open(path)?);
        let mut first_type: Option<(String, String)> = None;
        for line in reader.lines() {
            let row: BeamRow = serde_json::from_str(&line?)?;
            if first_type
                .as_ref()
                .is_none_or(|(conversation, _)| *conversation != row.conversation_id)
            {
                first_type = Some((row.conversation_id.clone(), row.question_type.clone()));
            }
            let room = first_type.as_ref().map(|(_, room)| room.clone());
            if !visit(beam_question(row, room.unwrap_or_default())?)? {
                break;
            }
        }
        return Ok(());
    }
    struct Each<'a, F>(&'a mut F);
    impl<'de, F: FnMut(Question) -> Result<bool>> Visitor<'de> for Each<'_, F> {
        type Value = ();
        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("a LongMemEval question array")
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<(), A::Error> {
            while let Some(question) = seq.next_element::<Question>()? {
                if !(self.0)(question).map_err(serde::de::Error::custom)? {
                    // Drain the rest so the deserializer ends cleanly.
                    while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                    break;
                }
            }
            Ok(())
        }
    }
    let reader = BufReader::with_capacity(1 << 22, File::open(path)?);
    let mut deserializer = serde_json::Deserializer::from_reader(reader);
    serde::Deserializer::deserialize_seq(&mut deserializer, Each(&mut visit))?;
    Ok(())
}

fn check_chunks(questions: &Path, dump: &Path, limit: usize) -> Result<()> {
    #[derive(Deserialize)]
    struct DumpCase {
        question_id: String,
        #[serde(default)]
        chunks: Vec<DumpChunk>,
    }
    #[derive(Deserialize)]
    struct DumpChunk {
        session_id: String,
        text: String,
    }
    let mut expected = HashMap::new();
    for line in BufReader::new(File::open(dump)?).lines().take(limit) {
        let case: DumpCase = serde_json::from_str(&line?)?;
        let mut chunks = case
            .chunks
            .into_iter()
            .map(|chunk| (chunk.session_id, chunk.text))
            .collect::<Vec<_>>();
        chunks.sort();
        expected.insert(case.question_id, chunks);
    }
    let (mut equal, mut compared, mut missing, mut extra) = (0, 0, 0usize, 0usize);
    for_each_question(questions, |question| {
        if let Some(want) = expected.get(&question.question_id) {
            let mut got = question
                .sessions()
                .into_iter()
                .flat_map(|session| {
                    let id = session.id;
                    session
                        .chunks
                        .into_iter()
                        .map(move |text| (id.clone(), text))
                })
                .collect::<Vec<_>>();
            got.sort();
            compared += 1;
            let want_set = want.iter().collect::<HashSet<_>>();
            let got_set = got.iter().collect::<HashSet<_>>();
            missing += want_set.difference(&got_set).count();
            extra += got_set.difference(&want_set).count();
            if &got == want {
                equal += 1;
            } else if std::env::var_os("CHUNK_DIFF").is_some() && compared - equal == 1 {
                for (label, from, to) in [
                    ("dumped only", &want_set, &got_set),
                    ("rebuilt only", &got_set, &want_set),
                ] {
                    for (id, text) in from.difference(to) {
                        eprintln!("--- {label} {id}\n{text}\n");
                    }
                }
            } else if compared - equal <= 3 {
                let sample = want_set.difference(&got_set).next();
                eprintln!(
                    "{}: {} dumped, {} rebuilt; first missing {:?}",
                    question.question_id,
                    want.len(),
                    got.len(),
                    sample.map(|(id, text)| (id, text.chars().take(160).collect::<String>()))
                );
            }
        }
        Ok(compared < expected.len())
    })?;
    println!(
        "{equal}/{compared} questions rebuilt the dumped chunk multiset exactly; {missing} dumped chunks missing, {extra} extra"
    );
    Ok(())
}

/// Packed little-endian MiniLM vectors keyed by sha256 of the embedded text.
struct VectorCache {
    vectors: HashMap<[u8; 32], Vec<f32>>,
    writer: BufWriter<File>,
}

impl VectorCache {
    fn open(path: &Path) -> Result<Self> {
        let record = 32 + palace::DIMENSIONS * 4;
        let mut vectors = HashMap::new();
        if path.exists() {
            let mut bytes = Vec::new();
            File::open(path)?.read_to_end(&mut bytes)?;
            let whole = bytes.len() / record * record;
            for packed in bytes[..whole].chunks_exact(record) {
                let key: [u8; 32] = packed[..32].try_into()?;
                let (floats, _) = packed[32..].as_chunks::<4>();
                vectors.insert(
                    key,
                    floats.iter().copied().map(f32::from_le_bytes).collect(),
                );
            }
            if whole != bytes.len() {
                let file = OpenOptions::new().write(true).open(path)?;
                file.set_len(whole as u64)?;
            }
        }
        let writer = BufWriter::new(OpenOptions::new().create(true).append(true).open(path)?);
        Ok(Self { vectors, writer })
    }

    fn key(text: &str) -> [u8; 32] {
        Sha256::digest(text.as_bytes()).into()
    }

    fn get(&self, text: &str) -> Result<Vec<f32>> {
        self.vectors
            .get(&Self::key(text))
            .cloned()
            .context("text is missing from the vector cache; run `embed` first")
    }

    fn contains(&self, text: &str) -> bool {
        self.vectors.contains_key(&Self::key(text))
    }

    fn fill(&mut self, encoder: &MiniLm, texts: &[String]) -> Result<()> {
        let refs = texts.iter().map(String::as_str).collect::<Vec<_>>();
        let vectors = encoder.embed(&refs)?;
        for (text, vector) in texts.iter().zip(vectors) {
            let key = Self::key(text);
            self.writer.write_all(&key)?;
            for value in &vector {
                self.writer.write_all(&value.to_le_bytes())?;
            }
            self.vectors.insert(key, vector);
        }
        self.writer.flush()?;
        Ok(())
    }
}

fn encoder(workers: usize) -> Result<MiniLm> {
    let (model, vocab) = palace::pinned_minilm();
    MiniLm::open(&model, &vocab, workers)
}

fn embed(questions: &Path, cache: &Path, workers: usize) -> Result<()> {
    let encoder = encoder(workers)?;
    let mut cache = VectorCache::open(cache)?;
    eprintln!("cache holds {} vectors", cache.vectors.len());
    let started = Instant::now();
    let mut pending = Vec::new();
    let mut queued = HashSet::new();
    let mut embedded = 0usize;
    let mut seen_questions = 0usize;
    for_each_question(questions, |question| {
        seen_questions += 1;
        let mut texts = vec![question.question.clone()];
        for session in question.sessions() {
            texts.extend(session.chunks);
        }
        for text in texts {
            if !cache.contains(&text) && queued.insert(VectorCache::key(&text)) {
                pending.push(text);
            }
        }
        if pending.len() >= 20_000 {
            cache.fill(&encoder, &pending)?;
            embedded += pending.len();
            pending.clear();
            queued.clear();
            eprintln!(
                "embedded {embedded} new texts after {seen_questions} questions in {:.0}s",
                started.elapsed().as_secs_f64()
            );
        }
        Ok(true)
    })?;
    cache.fill(&encoder, &pending)?;
    embedded += pending.len();
    eprintln!(
        "embedded {embedded} new texts; cache holds {} vectors; {:.0}s",
        cache.vectors.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

/// One strategy at one budget. `family` groups budgets for the miss ledger:
/// the widest member decides `outside_budget` against `never_visited`.
struct Plan {
    name: &'static str,
    family: &'static str,
    strategy: Strategy,
    config: SearchConfig,
}

fn regional(regions: usize, chunks: usize, depth: usize) -> SearchConfig {
    SearchConfig {
        limit: HITS,
        depth,
        max_regions: regions,
        max_chunks: chunks,
        max_postings: chunks.saturating_mul(10),
        rescue: 40,
        ..SearchConfig::default()
    }
}

fn hybrid(graph: usize, rescue: usize, depth: usize) -> SearchConfig {
    SearchConfig {
        depth,
        rescue,
        graph_candidates: Some(graph),
        ..SearchConfig::hybrid(HITS)
    }
}

/// Budgets are fixed here before any question is read. Pooled budgets scale
/// with an index of about a hundred times more passages.
fn plans(pooled: bool) -> Vec<Plan> {
    let scale = if pooled { 16 } else { 1 };
    let mut plans = vec![
        Plan {
            name: "exhaustive",
            family: "exhaustive",
            strategy: Strategy::Exact,
            config: SearchConfig {
                limit: HITS,
                depth: HITS,
                ..SearchConfig::default()
            },
        },
        Plan {
            name: "global",
            family: "global",
            strategy: Strategy::Global,
            config: SearchConfig {
                limit: HITS,
                depth: 200,
                ..SearchConfig::default()
            },
        },
        Plan {
            name: "global_wide",
            family: "global",
            strategy: Strategy::Global,
            config: SearchConfig {
                limit: HITS,
                depth: 800,
                graph_width: 800,
                ..SearchConfig::default()
            },
        },
        Plan {
            name: "hybrid",
            family: "hybrid",
            strategy: Strategy::Hybrid,
            config: SearchConfig::hybrid(HITS),
        },
        Plan {
            name: "hybrid_wide",
            family: "hybrid",
            strategy: Strategy::Hybrid,
            config: hybrid(600, 240, 800),
        },
    ];
    for (name, regions, chunks, depth) in [
        ("regional_b1", 8, 512, 100),
        ("regional_b2", 16, 1024, 200),
        ("regional_b3", 32, 2048, 400),
        ("regional_b4", 64, 4096, 800),
    ] {
        plans.push(Plan {
            name,
            family: "regional",
            strategy: Strategy::Regional,
            config: regional(regions * scale, chunks * scale, depth),
        });
    }
    plans
}

fn embedding() -> Embedding {
    loci_search::generation::minilm_embedding()
}

fn remove_index(db: &Path) {
    for suffix in ["", "-wal", "-shm", ".hnsw"] {
        let mut path = db.as_os_str().to_owned();
        path.push(suffix);
        let _ = std::fs::remove_file(PathBuf::from(path));
    }
}

fn passages(
    sessions: &[Session],
    cache: &VectorCache,
    room: &str,
    filed_at: &str,
) -> Result<Vec<Passage>> {
    let mut passages = Vec::new();
    for session in sessions {
        for (index, text) in session.chunks.iter().enumerate() {
            let mut metadata = BTreeMap::new();
            if !room.is_empty() {
                metadata.insert("room".into(), Value::String(room.into()));
            }
            if !session.created_at.is_empty() {
                metadata.insert(
                    "created_at".into(),
                    Value::String(session.created_at.clone()),
                );
            }
            metadata.insert("filed_at".into(), Value::String(filed_at.into()));
            passages.push(Passage {
                id: format!("{}#{index}", session.id),
                document: session.id.clone(),
                revision: "1".into(),
                start: 0,
                end: text.len() as u64,
                text: text.clone(),
                metadata,
                vector: cache.get(text)?,
            });
        }
    }
    Ok(passages)
}

fn prepare(engine: &mut Engine, plans: &[Plan]) -> Result<()> {
    for plan in plans {
        engine.prepare(plan.strategy, &plan.config)?;
    }
    Ok(())
}

fn session_of(id: &str) -> &str {
    id.rsplit_once('#').map_or(id, |(session, _)| session)
}

fn ranked_sessions(result: &SearchResult) -> Vec<String> {
    let mut seen = HashSet::new();
    result
        .hits
        .iter()
        .filter(|hit| seen.insert(hit.source.document.as_str()))
        .take(10)
        .map(|hit| hit.source.document.clone())
        .collect()
}

struct Outcome {
    sessions: Vec<String>,
    /// The first ten drawers as (session, text), best first, for evidence turns.
    top: Vec<(String, String)>,
    candidates: HashSet<String>,
    ms: f64,
    scored: usize,
    visited: usize,
}

/// Run each plan twice and keep the second (warm) timing.
fn answer(engine: &Engine, query: &Query, plan: &Plan, now: &str) -> Result<Outcome> {
    let config = SearchConfig {
        palace_now: Some(now.to_string()),
        ..plan.config.clone()
    };
    let cold = engine.search_prepared(query, plan.strategy, &config)?;
    let started = Instant::now();
    let warm = engine.search_prepared(query, plan.strategy, &config)?;
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    let sessions = ranked_sessions(&warm);
    ensure!(
        sessions == ranked_sessions(&cold),
        "{} ranked differently on a repeat search",
        plan.name
    );
    Ok(Outcome {
        candidates: warm
            .candidates
            .iter()
            .map(|id| session_of(id).to_string())
            .collect(),
        top: warm
            .hits
            .iter()
            .take(10)
            .map(|hit| (hit.source.document.clone(), hit.source.text.clone()))
            .collect(),
        sessions,
        ms,
        scored: warm.work.rerank_vector_comparisons,
        visited: warm.work.regional_chunks_scored
            + warm.work.vector_comparisons
            + warm.work.graph_vector_comparisons.unwrap_or(0),
    })
}

fn evaluate(
    engine: &Engine,
    plans: &[Plan],
    question: &Question,
    vector: Vec<f32>,
    drawers: usize,
    index_ms: f64,
) -> Result<Value> {
    let now = question.now()?;
    let query = Query {
        id: question.question_id.clone(),
        text: question.question.clone(),
        embedding: embedding(),
        vector,
        group: question.question_type.clone(),
        judgments: BTreeMap::new(),
        required: Vec::new(),
    };
    let outcomes = plans
        .iter()
        .map(|plan| answer(engine, &query, plan, &now))
        .collect::<Result<Vec<_>>>()?;
    let gold = &question.answer_session_ids;
    let exhaustive = &outcomes[0].sessions;
    let mut results = serde_json::Map::new();
    for (plan, outcome) in plans.iter().zip(&outcomes) {
        let widest = plans
            .iter()
            .zip(&outcomes)
            .rfind(|(other, _)| other.family == plan.family)
            .map(|(_, outcome)| &outcome.candidates)
            .expect("plan belongs to its own family");
        let ledger = |cutoff: usize| {
            let top = &outcome.sessions[..outcome.sessions.len().min(cutoff)];
            let reference = &exhaustive[..exhaustive.len().min(cutoff)];
            gold.iter()
                .filter(|id| !top.contains(id))
                .map(|id| {
                    let reason = if outcome.candidates.contains(id) {
                        "ranked_too_low"
                    } else if widest.contains(id) {
                        "outside_budget"
                    } else {
                        "never_visited"
                    };
                    json!({"gold": id, "reason": reason, "exhaustive_hit": reference.contains(id)})
                })
                .collect::<Vec<_>>()
        };
        let any = |k: usize| {
            gold.iter()
                .any(|id| outcome.sessions.iter().take(k).any(|s| s == id))
        };
        let all = |k: usize| {
            gold.iter()
                .all(|id| outcome.sessions.iter().take(k).any(|s| s == id))
        };
        let mut record = json!({
            "sessions": outcome.sessions,
            "any1": any(1), "any5": any(5), "any10": any(10),
            "all5": all(5), "all10": all(10),
            "ms": outcome.ms,
            "scored": outcome.scored,
            "visited": outcome.visited,
            "ledger5": ledger(5),
            "ledger10": ledger(10),
        });
        if !question.evidence.is_empty() {
            // Each cited turn's best rank among the drawers of its own session.
            let ranks = question
                .evidence
                .iter()
                .map(|(session, turn)| {
                    outcome
                        .top
                        .iter()
                        .position(|(document, text)| document == session && turn_held(turn, text))
                })
                .collect::<Vec<_>>();
            let found = |k: usize| {
                ranks
                    .iter()
                    .filter(|rank| rank.is_some_and(|rank| rank < k))
                    .count()
            };
            record["turns"] = json!({
                "n": ranks.len(),
                "found5": found(5),
                "found10": found(10),
                "any5": found(5) > 0, "all5": found(5) == ranks.len(),
                "any10": found(10) > 0, "all10": found(10) == ranks.len(),
            });
        }
        results.insert(plan.name.into(), record);
    }
    Ok(json!({
        "question_id": question.question_id,
        "question_type": question.question_type,
        "development": palace::development_half(&question.question_id),
        "gold": gold,
        "drawers": drawers,
        "index_ms": index_ms,
        "plans": results,
    }))
}

fn done_questions(results: &Path) -> Result<HashSet<String>> {
    let mut done = HashSet::new();
    if results.exists() {
        for line in BufReader::new(File::open(results)?).lines() {
            let value: Value = serde_json::from_str(&line?)?;
            if let Some(id) = value["question_id"].as_str() {
                done.insert(id.to_string());
            }
        }
    }
    Ok(done)
}

/// Mean per-question query embedding time in one warm encoder process.
fn time_query_embedding(texts: &[String]) -> Result<f64> {
    let encoder = encoder(1)?;
    let refs = texts.iter().map(String::as_str).collect::<Vec<_>>();
    let started = Instant::now();
    encoder.embed(&refs)?;
    Ok(started.elapsed().as_secs_f64() * 1000.0 / texts.len().max(1) as f64)
}

fn run(
    questions: &Path,
    cache: &Path,
    out: &Path,
    pooled: bool,
    limit: Option<usize>,
    every: usize,
) -> Result<()> {
    std::fs::create_dir_all(out)?;
    let cache = VectorCache::open(cache)?;
    eprintln!("cache holds {} vectors", cache.vectors.len());
    let results_path = out.join("results.jsonl");
    let done = done_questions(&results_path)?;
    let mut results = BufWriter::new(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&results_path)?,
    );
    let plans = plans(pooled);
    let limit = limit.unwrap_or(usize::MAX);
    let mut asked = Vec::new();
    let mut scored = 0usize;
    let mut sampled = move |question: &Question| {
        if !question.scored() {
            return false;
        }
        scored += 1;
        (scored - 1).is_multiple_of(every)
    };
    if pooled {
        // Pass one: every distinct session once, and the questions without their haystacks.
        let mut sessions = Vec::new();
        let mut known = HashMap::<String, [u8; 32]>::new();
        let mut conflicts = 0usize;
        let mut pending = Vec::new();
        for_each_question(questions, |mut question| {
            // The pool is the haystacks of the questions asked, so `--limit` sets its size.
            if !sampled(&question) {
                return Ok(true);
            }
            for session in question.sessions() {
                let digest: [u8; 32] = Sha256::digest(session.chunks.join("\u{1}")).into();
                match known.get(&session.id) {
                    Some(seen) => conflicts += usize::from(*seen != digest),
                    None => {
                        known.insert(session.id.clone(), digest);
                        sessions.push(session);
                    }
                }
            }
            question.haystack_sessions.clear();
            pending.push(question);
            Ok(pending.len() < limit)
        })?;
        eprintln!(
            "{} distinct sessions, {conflicts} reused ids with different text, {} questions",
            sessions.len(),
            pending.len()
        );
        let db = out.join("pooled.sqlite");
        let started = Instant::now();
        if !db.exists() {
            let passages = passages(&sessions, &cache, "", "2023-01-01T00:00:00Z")?;
            eprintln!("ingesting {} pooled passages", passages.len());
            ingest_compact_with_profile(
                &db,
                passages,
                embedding(),
                LEAF_SIZE,
                Some(RetrievalProfile::Palace),
            )?;
        }
        drop(sessions);
        let mut engine = Engine::open(&db)?;
        prepare(&mut engine, &plans)?;
        let index_ms = started.elapsed().as_secs_f64() * 1000.0;
        let drawers = engine.manifest.chunks;
        eprintln!("pooled index of {drawers} passages ready in {index_ms:.0} ms");
        for question in &pending {
            asked.push(question.question.clone());
            if done.contains(&question.question_id) {
                continue;
            }
            let vector = cache.get(&question.question)?;
            let record = evaluate(&engine, &plans, question, vector, drawers, index_ms)?;
            writeln!(results, "{record}")?;
            results.flush()?;
            progress(&record, asked.len());
        }
    } else {
        let db = out.join("question.sqlite");
        // (haystack, engine, drawers, index ms): BEAM questions of one conversation share it.
        let mut current: Option<(String, Engine, usize, f64)> = None;
        for_each_question(questions, |question| {
            if !sampled(&question) {
                return Ok(true);
            }
            asked.push(question.question.clone());
            if done.contains(&question.question_id) {
                return Ok(asked.len() < limit);
            }
            if current
                .as_ref()
                .is_none_or(|(haystack, ..)| haystack != question.haystack())
            {
                current = None;
                let started = Instant::now();
                let sessions = question.sessions();
                let passages = passages(&sessions, &cache, question.room(), &question.now()?)?;
                let drawers = passages.len();
                remove_index(&db);
                ingest_compact_with_profile(
                    &db,
                    passages,
                    embedding(),
                    LEAF_SIZE,
                    Some(RetrievalProfile::Palace),
                )?;
                let mut engine = Engine::open(&db)?;
                prepare(&mut engine, &plans)?;
                let index_ms = started.elapsed().as_secs_f64() * 1000.0;
                current = Some((question.haystack().to_string(), engine, drawers, index_ms));
            }
            let (_, engine, drawers, index_ms) = current.as_ref().expect("built above");
            let vector = cache.get(&question.question)?;
            let record = evaluate(engine, &plans, &question, vector, *drawers, *index_ms)?;
            writeln!(results, "{record}")?;
            results.flush()?;
            progress(&record, asked.len());
            Ok(asked.len() < limit)
        })?;
        drop(current);
        remove_index(&db);
    }
    let embed_ms = time_query_embedding(&asked)?;
    let meta = json!({
        "pooled": pooled,
        "questions": asked.len(),
        "query_embedding_ms_mean": embed_ms,
        "plans": plans.iter().map(|plan| json!({
            "name": plan.name,
            "family": plan.family,
            "strategy": format!("{:?}", plan.strategy),
            "config": plan.config,
        })).collect::<Vec<_>>(),
    });
    std::fs::write(
        out.join("run.json"),
        serde_json::to_string_pretty(&meta)? + "\n",
    )?;
    eprintln!("{meta}");
    Ok(())
}

fn progress(record: &Value, count: usize) {
    if count.is_multiple_of(10) {
        let plans = &record["plans"];
        eprintln!(
            "q{count} {} drawers {} index {:.0}ms exhaustive {:.1}ms hybrid {:.1}ms b2 {:.1}ms",
            record["question_id"],
            record["drawers"],
            record["index_ms"].as_f64().unwrap_or(0.0),
            plans["exhaustive"]["ms"].as_f64().unwrap_or(0.0),
            plans["hybrid"]["ms"].as_f64().unwrap_or(0.0),
            plans["regional_b2"]["ms"].as_f64().unwrap_or(0.0),
        );
    }
}

fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((sorted.len() as f64 * fraction).ceil() as usize).clamp(1, sorted.len());
    sorted[rank - 1]
}

#[derive(Default)]
struct Tally {
    questions: usize,
    any1: usize,
    any5: usize,
    any10: usize,
    all5: usize,
    all10: usize,
    ms: Vec<f64>,
    scored: f64,
    visited: f64,
    /// (reason, exhaustive also missed) -> count, at @5.
    ledger: BTreeMap<(String, bool), usize>,
    /// Questions whose any@5 differs from exhaustive: (wins, losses).
    versus: (usize, usize),
    /// BEAM evidence turns: questions that cite turns, then any/all at 5 and 10 drawers.
    turn_questions: usize,
    turn_any5: usize,
    turn_all5: usize,
    turn_any10: usize,
    turn_all10: usize,
    /// Sum over questions of the share of cited turns in the top 5 drawers.
    turn_share5: f64,
    /// Questions whose turn all@5 differs from exhaustive: (wins, losses).
    turn_versus: (usize, usize),
}

fn summarize(results: &Path) -> Result<()> {
    let mut records = Vec::new();
    for line in BufReader::new(File::open(results)?).lines() {
        records.push(serde_json::from_str::<Value>(&line?)?);
    }
    ensure!(!records.is_empty(), "no results in {}", results.display());
    let names = records[0]["plans"]
        .as_object()
        .context("plans")?
        .keys()
        .cloned()
        .collect::<Vec<_>>();
    let order = plans(false)
        .iter()
        .map(|plan| plan.name.to_string())
        .filter(|name| names.contains(name))
        .collect::<Vec<_>>();
    let drawers = records
        .iter()
        .filter_map(|record| record["drawers"].as_u64())
        .collect::<Vec<_>>();
    println!(
        "{} questions, {} development / {} held-out; drawers per index mean {:.0}, max {}",
        records.len(),
        records.iter().filter(|r| r["development"] == true).count(),
        records.iter().filter(|r| r["development"] == false).count(),
        drawers.iter().sum::<u64>() as f64 / drawers.len().max(1) as f64,
        drawers.iter().max().copied().unwrap_or(0)
    );
    let mut index_ms = records
        .iter()
        .filter_map(|record| record["index_ms"].as_f64())
        .collect::<Vec<_>>();
    index_ms.sort_by(f64::total_cmp);
    println!(
        "index build (ingest + prepare) p50 {:.0} ms, p95 {:.0} ms",
        percentile(&index_ms, 0.5),
        percentile(&index_ms, 0.95)
    );
    let mut tallies = BTreeMap::new();
    for subset in ["all", "development", "held-out"] {
        println!("\n## {subset}\n");
        println!(
            "| plan | n | any@1 | any@5 | any@10 | all@5 | all@10 | p50 ms | p95 ms | scored/q | visited/q | +/- any@5 vs exhaustive |"
        );
        println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
        for name in &order {
            let mut tally = Tally::default();
            for record in &records {
                let development = record["development"] == true;
                if (subset == "development" && !development)
                    || (subset == "held-out" && development)
                {
                    continue;
                }
                let plan = &record["plans"][name];
                let reference = &record["plans"]["exhaustive"];
                tally.questions += 1;
                let flag = |key: &str| usize::from(plan[key] == true);
                tally.any1 += flag("any1");
                tally.any5 += flag("any5");
                tally.any10 += flag("any10");
                tally.all5 += flag("all5");
                tally.all10 += flag("all10");
                tally.ms.push(plan["ms"].as_f64().unwrap_or(0.0));
                tally.scored += plan["scored"].as_f64().unwrap_or(0.0);
                tally.visited += plan["visited"].as_f64().unwrap_or(0.0);
                match (plan["any5"] == true, reference["any5"] == true) {
                    (true, false) => tally.versus.0 += 1,
                    (false, true) => tally.versus.1 += 1,
                    _ => {}
                }
                let turns = &plan["turns"];
                if let Some(n) = turns["n"].as_u64() {
                    let flag = |key: &str| usize::from(turns[key] == true);
                    tally.turn_questions += 1;
                    tally.turn_any5 += flag("any5");
                    tally.turn_all5 += flag("all5");
                    tally.turn_any10 += flag("any10");
                    tally.turn_all10 += flag("all10");
                    tally.turn_share5 +=
                        turns["found5"].as_u64().unwrap_or(0) as f64 / n.max(1) as f64;
                    match (turns["all5"] == true, reference["turns"]["all5"] == true) {
                        (true, false) => tally.turn_versus.0 += 1,
                        (false, true) => tally.turn_versus.1 += 1,
                        _ => {}
                    }
                }
                for miss in plan["ledger5"].as_array().into_iter().flatten() {
                    let reason = miss["reason"].as_str().unwrap_or("?").to_string();
                    let scorer_miss = miss["exhaustive_hit"] != true;
                    *tally.ledger.entry((reason, scorer_miss)).or_default() += 1;
                }
            }
            tally.ms.sort_by(f64::total_cmp);
            let n = tally.questions.max(1) as f64;
            println!(
                "| {name} | {} | {} | {} | {} | {} | {} | {:.2} | {:.2} | {:.0} | {:.0} | +{}/-{} |",
                tally.questions,
                tally.any1,
                tally.any5,
                tally.any10,
                tally.all5,
                tally.all10,
                percentile(&tally.ms, 0.5),
                percentile(&tally.ms, 0.95),
                tally.scored / n,
                tally.visited / n,
                tally.versus.0,
                tally.versus.1,
            );
            tallies.insert((subset, name.clone()), tally);
        }
        if tallies[&(subset, "exhaustive".to_string())].turn_questions > 0 {
            println!("\nEvidence turns among the top drawers (BEAM):\n");
            println!(
                "| plan | n | turn any@5 | turn all@5 | turn any@10 | turn all@10 | mean share@5 | +/- turn all@5 vs exhaustive |"
            );
            println!("|---|---|---|---|---|---|---|---|");
            for name in &order {
                let tally = &tallies[&(subset, name.clone())];
                println!(
                    "| {name} | {} | {} | {} | {} | {} | {:.3} | +{}/-{} |",
                    tally.turn_questions,
                    tally.turn_any5,
                    tally.turn_all5,
                    tally.turn_any10,
                    tally.turn_all10,
                    tally.turn_share5 / tally.turn_questions.max(1) as f64,
                    tally.turn_versus.0,
                    tally.turn_versus.1,
                );
            }
        }
    }
    let all = |name: &str| &tallies[&("all", name.to_string())];
    let exhaustive = all("exhaustive");
    if exhaustive.questions == 470 {
        println!("\n## exhaustive vs palace-rs baseline (470 questions)\n");
        println!("| metric | palace-rs | loci exhaustive | diff |");
        println!("|---|---|---|---|");
        for (metric, baseline) in BASELINE {
            let ours = match metric {
                "any@1" => exhaustive.any1,
                "any@5" => exhaustive.any5,
                "any@10" => exhaustive.any10,
                "all@5" => exhaustive.all5,
                _ => exhaustive.all10,
            };
            println!(
                "| {metric} | {baseline} | {ours} | {:+} |",
                ours as i64 - baseline as i64
            );
        }
    }
    if exhaustive.turn_questions > 0 && exhaustive.questions == 625 {
        println!("\n## exhaustive vs palace-rs BEAM 1M baseline (625 questions)\n");
        println!("| metric | palace-rs | loci exhaustive | diff |");
        println!("|---|---|---|---|");
        for (metric, baseline) in BEAM_BASELINE {
            let ours = match metric {
                "any@1" => exhaustive.any1,
                "any@5" => exhaustive.any5,
                "all@5" => exhaustive.all5,
                "turn any@5" => exhaustive.turn_any5,
                "turn all@5" => exhaustive.turn_all5,
                "turn any@10" => exhaustive.turn_any10,
                _ => exhaustive.turn_all10,
            };
            println!(
                "| {metric} | {baseline} | {ours} | {:+} |",
                ours as i64 - baseline as i64
            );
        }
    }
    println!("\n## miss ledger at @5 (gold sessions missed; all questions)\n");
    println!(
        "Each cell is all misses / misses that exhaustive Palace scoring ranked in its top 5 (the ones candidate generation caused).\n"
    );
    println!("| plan | never_visited | outside_budget | ranked_too_low | total |");
    println!("|---|---|---|---|---|");
    for name in &order {
        let tally = all(name);
        let count = |reason: Option<&str>, caused: bool| {
            tally
                .ledger
                .iter()
                .filter(|((kind, scorer_miss), _)| {
                    reason.is_none_or(|reason| kind == reason) && (!caused || !*scorer_miss)
                })
                .map(|(_, count)| count)
                .sum::<usize>()
        };
        let cell =
            |reason: Option<&str>| format!("{} / {}", count(reason, false), count(reason, true));
        println!(
            "| {name} | {} | {} | {} | {} |",
            cell(Some("never_visited")),
            cell(Some("outside_budget")),
            cell(Some("ranked_too_low")),
            cell(None),
        );
    }
    // Budget choice, fixed before reading held-out rows: the cheapest regional
    // budget whose development any@5 and all@5 are each within one question of exhaustive.
    // BEAM has ten sessions per conversation, so session @5 is easy there; its
    // rule also holds evidence-turn any@5 and all@5 within one question.
    let development = |name: &str| &tallies[&("development", name.to_string())];
    let reference = development("exhaustive");
    let chosen = order
        .iter()
        .filter(|name| name.starts_with("regional"))
        .find(|name| {
            let tally = development(name);
            tally.any5 + 1 >= reference.any5
                && tally.all5 + 1 >= reference.all5
                && tally.turn_any5 + 1 >= reference.turn_any5
                && tally.turn_all5 + 1 >= reference.turn_all5
        });
    match chosen {
        Some(name) => {
            let held = &tallies[&("held-out", name.clone())];
            let held_reference = &tallies[&("held-out", "exhaustive".to_string())];
            println!(
                "\nDevelopment rule picks {name}. Held-out: any@5 {} vs exhaustive {}, all@5 {} vs {}, p50 {:.2} ms vs {:.2} ms.",
                held.any5,
                held_reference.any5,
                held.all5,
                held_reference.all5,
                percentile(&held.ms, 0.5),
                percentile(&held_reference.ms, 0.5)
            );
        }
        None => println!("\nNo regional budget is within one development question of exhaustive."),
    }
    let meta = results.with_file_name("run.json");
    if meta.exists() {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(meta)?)?;
        println!(
            "\nQuery embedding (one warm MiniLM process, not in the search timings): {:.2} ms mean",
            meta["query_embedding_ms_mean"].as_f64().unwrap_or(0.0)
        );
    }
    Ok(())
}
