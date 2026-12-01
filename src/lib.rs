pub mod bench;
pub mod durable;
pub mod elastic;
pub mod embedding;
pub mod fixture;
pub mod generation;
mod graph;
pub mod index;
pub mod links;
pub mod overlay;
pub mod palace;
pub mod profile;
pub mod ranking;
mod regional;
pub mod remote;
pub mod store;
mod topology;
pub mod walk;

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Embedding {
    pub model_revision: String,
    pub dimensions: usize,
    pub normalization: Normalization,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Normalization {
    L2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Passage {
    pub id: String,
    pub document: String,
    pub revision: String,
    pub start: u64,
    pub end: u64,
    pub text: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub vector: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Query {
    pub id: String,
    pub text: String,
    pub embedding: Embedding,
    pub vector: Vec<f32>,
    #[serde(default = "default_group")]
    pub group: String,
    #[serde(default)]
    pub judgments: BTreeMap<String, u8>,
    #[serde(default)]
    pub required: Vec<String>,
}

fn default_group() -> String {
    "general".into()
}

fn normalize(vector: &[f32], dimensions: usize) -> Result<Vec<f32>> {
    ensure!(
        dimensions > 0 && vector.len() == dimensions,
        "vector dimension mismatch"
    );
    let norm = vector
        .iter()
        .map(|&value| f64::from(value).powi(2))
        .sum::<f64>()
        .sqrt();
    ensure!(
        norm.is_finite() && norm > 0.0,
        "vector must be finite and nonzero"
    );
    Ok(vector
        .iter()
        .map(|&value| (f64::from(value) / norm) as f32)
        .collect())
}

/// Map items on all available cores, preserving order.
fn parallel_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
    if threads <= 1 || items.len() < 2 {
        return items.iter().map(f).collect();
    }
    let f = &f;
    std::thread::scope(|scope| {
        let workers = items
            .chunks(items.len().div_ceil(threads))
            .map(|part| scope.spawn(move || part.iter().map(f).collect::<Vec<_>>()))
            .collect::<Vec<_>>();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().expect("worker thread panicked"))
            .collect()
    })
}

/// Lowercase hex of a digest.
fn hex(digest: &[u8]) -> String {
    use std::fmt::Write;
    digest
        .iter()
        .fold(String::with_capacity(digest.len() * 2), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

fn cosine(left: &[f32], right: &[f32]) -> f32 {
    let (left, left_tail) = left.as_chunks::<8>();
    let (right, right_tail) = right.as_chunks::<8>();
    let mut lanes = [0.0; 8];
    for (a, b) in left.iter().zip(right) {
        for lane in 0..lanes.len() {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    lanes.into_iter().sum::<f32>()
        + left_tail
            .iter()
            .zip(right_tail)
            .map(|(a, b)| a * b)
            .sum::<f32>()
}

fn terms(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|character: char| !character.is_alphanumeric())
        .filter(|term| !term.is_empty())
        .map(str::to_lowercase)
}
