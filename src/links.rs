//! Passage-to-passage "mentions" links: passage A links to B when A's body contains B's title.
use crate::{parallel_map, terms};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    hash::{BuildHasherDefault, Hasher},
    io::{BufReader, BufWriter, ErrorKind, Read, Write},
    path::Path,
};

const FILE_MAGIC: &[u8; 8] = b"LOCILINK";
const FILE_VERSION: u32 = 2;
/// Longest title, in tokens, that the body scan can match.
pub const MAX_TITLE_TOKENS: usize = 8;
/// Passages one title may name before the extra ones are dropped.
pub const MAX_TARGETS: usize = 4;
/// Distinct out-links kept per passage, in order of first mention.
pub const MAX_OUT_DEGREE: usize = 32;
/// Single-token titles more common than this are ordinary words, not names.
pub const MAX_SINGLE_TOKEN_DF: usize = 2000;
/// A first line longer than this is prose, not a title.
const MAX_TITLE_BYTES: usize = 200;

const STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "an", "and", "are", "as", "at", "be", "before", "but", "by",
    "de", "der", "die", "do", "el", "for", "from", "he", "her", "his", "i", "if", "in", "into",
    "is", "it", "its", "la", "le", "me", "my", "new", "no", "not", "of", "on", "one", "or", "our",
    "out", "over", "s", "she", "so", "that", "the", "their", "them", "they", "this", "to", "up",
    "was", "we", "were", "with", "you", "your",
];

/// Keys are already well-mixed 64-bit hashes.
#[derive(Default)]
struct IdentityHasher(u64);

impl Hasher for IdentityHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 << 8) | u64::from(byte);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

type TitleMap = HashMap<u64, Vec<u32>, BuildHasherDefault<IdentityHasher>>;

fn token_hash(token: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in token.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    }
    mix(hash)
}

fn mix(mut value: u64) -> u64 {
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn extend(sequence: u64, token: u64) -> u64 {
    mix(sequence.rotate_left(23) ^ token)
}

fn sequence_hash(tokens: &[u64]) -> u64 {
    tokens
        .iter()
        .fold(0x6c6f_6369_6c69_6e6b, |hash, &token| extend(hash, token))
}

/// A passage's title and the body text that follows it.
///
/// The `title` metadata wins; otherwise a short first line followed by a blank line.
pub fn split_title<'a>(text: &'a str, metadata: Option<&'a str>) -> (Option<&'a str>, &'a str) {
    if let Some(title) = metadata.filter(|title| !title.trim().is_empty()) {
        let body = text
            .strip_prefix(title)
            .and_then(|rest| rest.strip_prefix("\n\n"))
            .unwrap_or(text);
        return (Some(title), body);
    }
    match text.split_once("\n\n") {
        Some((first, body))
            if !first.trim().is_empty()
                && first.len() <= MAX_TITLE_BYTES
                && !first.contains('\n') =>
        {
            (Some(first), body)
        }
        _ => (None, text),
    }
}

/// Title tokens with a trailing parenthetical removed: "Thriller (album)" becomes `thriller`.
pub fn title_tokens(title: &str) -> Vec<String> {
    let trimmed = title.trim();
    let base = match trimmed.rfind(" (") {
        Some(open) if trimmed.ends_with(')') && open > 0 => &trimmed[..open],
        _ => trimmed,
    };
    terms(base).collect()
}

#[derive(Debug, Default, Serialize)]
pub struct LinkStats {
    pub passages: usize,
    /// Passages with an extractable title.
    pub titled: usize,
    /// Titled passages kept as link targets.
    pub indexed_titles: usize,
    pub dropped_stopword_only: usize,
    pub dropped_common_single_token: usize,
    pub dropped_too_long: usize,
    /// Distinct normalized titles kept.
    pub distinct_titles: usize,
    /// Distinct normalized titles naming more than one passage.
    pub ambiguous_titles: usize,
    /// `ambiguous_titles / distinct_titles`.
    pub ambiguous_title_rate: f64,
    /// Indexed passages whose normalized title is shared with another passage.
    pub passages_with_ambiguous_title: usize,
    /// Distinct normalized titles naming more than `MAX_TARGETS` passages (extras dropped).
    pub overfull_titles: usize,
    pub edges: usize,
    /// Body title matches that resolved to more than one target passage.
    pub ambiguous_matches: usize,
    pub matches: usize,
    pub passages_with_out_links: usize,
    pub passages_with_in_links: usize,
    pub passages_at_out_degree_cap: usize,
    pub mean_out_degree: f64,
    pub max_in_degree: usize,
}

/// Directed mention links in compressed sparse rows, stored in both directions.
#[derive(Debug, PartialEq)]
pub struct Links {
    out_offsets: Vec<u64>,
    out_targets: Vec<u32>,
    in_offsets: Vec<u64>,
    in_targets: Vec<u32>,
    /// Normalized title key per passage (0 when the passage is not a link target), so
    /// a walk can tell which out-links came from one ambiguous title.
    titles: Vec<u64>,
}

impl Links {
    /// Build from `(title, body)` per passage id. `df` gives a token's document frequency.
    pub fn build(
        passages: &[(Option<&str>, &str)],
        df: impl Fn(&str) -> usize,
    ) -> (Self, LinkStats) {
        let mut stats = LinkStats {
            passages: passages.len(),
            ..LinkStats::default()
        };
        let stopwords = STOPWORDS.iter().copied().collect::<HashSet<_>>();
        let mut titles = TitleMap::default();
        let mut overfull = HashSet::new();
        let mut keys = vec![0_u64; passages.len()];
        for (id, (title, _)) in passages.iter().enumerate() {
            let Some(title) = title else { continue };
            stats.titled += 1;
            let tokens = title_tokens(title);
            if tokens
                .iter()
                .all(|token| stopwords.contains(token.as_str()))
            {
                stats.dropped_stopword_only += 1;
                continue;
            }
            if tokens.len() > MAX_TITLE_TOKENS {
                stats.dropped_too_long += 1;
                continue;
            }
            if tokens.len() == 1 && df(&tokens[0]) > MAX_SINGLE_TOKEN_DF {
                stats.dropped_common_single_token += 1;
                continue;
            }
            stats.indexed_titles += 1;
            let hashes = tokens
                .iter()
                .map(|token| token_hash(token))
                .collect::<Vec<_>>();
            let key = sequence_hash(&hashes);
            let targets = titles.entry(key).or_default();
            if targets.len() < MAX_TARGETS {
                targets.push(id as u32);
                keys[id] = key.max(1);
            } else {
                overfull.insert(key);
            }
        }
        stats.distinct_titles = titles.len();
        stats.overfull_titles = overfull.len();
        for targets in titles.values().filter(|targets| targets.len() > 1) {
            stats.ambiguous_titles += 1;
            stats.passages_with_ambiguous_title += targets.len();
        }
        stats.ambiguous_title_rate = if titles.is_empty() {
            0.0
        } else {
            stats.ambiguous_titles as f64 / titles.len() as f64
        };
        let ids = (0..passages.len()).collect::<Vec<_>>();
        let scanned = parallel_map(&ids, |&id| scan(id, passages[id].1, &titles));
        let mut out_offsets = Vec::with_capacity(passages.len() + 1);
        let mut out_targets = Vec::new();
        let mut in_degree = vec![0_u64; passages.len()];
        out_offsets.push(0);
        for (targets, matches, ambiguous) in scanned {
            stats.matches += matches;
            stats.ambiguous_matches += ambiguous;
            stats.passages_with_out_links += usize::from(!targets.is_empty());
            stats.passages_at_out_degree_cap += usize::from(targets.len() == MAX_OUT_DEGREE);
            for &target in &targets {
                in_degree[target as usize] += 1;
            }
            out_targets.extend(targets);
            out_offsets.push(out_targets.len() as u64);
        }
        let (in_offsets, in_targets) = transpose(&out_offsets, &out_targets, &in_degree);
        stats.edges = out_targets.len();
        stats.passages_with_in_links = in_degree.iter().filter(|&&degree| degree > 0).count();
        stats.max_in_degree = in_degree.iter().copied().max().unwrap_or(0) as usize;
        stats.mean_out_degree = if passages.is_empty() {
            0.0
        } else {
            out_targets.len() as f64 / passages.len() as f64
        };
        (
            Self {
                out_offsets,
                out_targets,
                in_offsets,
                in_targets,
                titles: keys,
            },
            stats,
        )
    }

    /// Normalized title key of `id`, or 0 when it is not a link target.
    pub fn title_key(&self, id: usize) -> u64 {
        self.titles[id]
    }

    pub fn len(&self) -> usize {
        self.out_offsets.len() - 1
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn edges(&self) -> usize {
        self.out_targets.len()
    }

    /// Passages whose titles `id` mentions.
    pub fn outgoing(&self, id: usize) -> &[u32] {
        &self.out_targets[self.out_offsets[id] as usize..self.out_offsets[id + 1] as usize]
    }

    /// Passages that mention `id`'s title.
    pub fn incoming(&self, id: usize) -> &[u32] {
        &self.in_targets[self.in_offsets[id] as usize..self.in_offsets[id + 1] as usize]
    }

    /// The `count` most-mentioned passages, highest in-degree first.
    pub fn hubs(&self, count: usize) -> Vec<(usize, usize)> {
        let mut degrees = (0..self.len())
            .map(|id| (id, self.incoming(id).len()))
            .collect::<Vec<_>>();
        degrees.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        degrees.truncate(count);
        degrees
    }

    pub fn save(&self, path: &Path, identity: &str) -> Result<()> {
        let temporary = path.with_extension("links.tmp");
        let mut out = BufWriter::new(File::create(&temporary)?);
        out.write_all(FILE_MAGIC)?;
        out.write_all(&FILE_VERSION.to_le_bytes())?;
        out.write_all(&(identity.len() as u64).to_le_bytes())?;
        out.write_all(identity.as_bytes())?;
        out.write_all(&(self.len() as u64).to_le_bytes())?;
        out.write_all(&(self.edges() as u64).to_le_bytes())?;
        for (offsets, targets) in [
            (&self.out_offsets, &self.out_targets),
            (&self.in_offsets, &self.in_targets),
        ] {
            for &offset in offsets {
                out.write_all(&offset.to_le_bytes())?;
            }
            for &target in targets {
                out.write_all(&target.to_le_bytes())?;
            }
        }
        for &key in &self.titles {
            out.write_all(&key.to_le_bytes())?;
        }
        out.into_inner()?.sync_all()?;
        std::fs::rename(&temporary, path)?;
        Ok(())
    }

    /// Load saved links, or `None` when absent or built for a different index.
    pub fn load(path: &Path, identity: &str) -> Result<Option<Self>> {
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut input = BufReader::new(file);
        let mut magic = [0; 8];
        input.read_exact(&mut magic)?;
        ensure!(
            &magic == FILE_MAGIC,
            "{} is not a Loci link graph",
            path.display()
        );
        if u32::from_le_bytes(read_array(&mut input)?) != FILE_VERSION {
            return Ok(None);
        }
        let stored_len = usize::try_from(u64::from_le_bytes(read_array(&mut input)?))?;
        let mut stored = vec![0; stored_len];
        input.read_exact(&mut stored)?;
        if stored != identity.as_bytes() {
            return Ok(None);
        }
        let nodes = usize::try_from(u64::from_le_bytes(read_array(&mut input)?))?;
        let edges = usize::try_from(u64::from_le_bytes(read_array(&mut input)?))?;
        let mut read_rows = || -> Result<(Vec<u64>, Vec<u32>)> {
            let mut offsets = Vec::with_capacity(nodes + 1);
            for _ in 0..=nodes {
                offsets.push(u64::from_le_bytes(read_array(&mut input)?));
            }
            ensure!(
                offsets[0] == 0
                    && offsets.windows(2).all(|pair| pair[0] <= pair[1])
                    && offsets[nodes] == edges as u64,
                "link offsets are inconsistent"
            );
            let mut targets = Vec::with_capacity(edges);
            for _ in 0..edges {
                let target = u32::from_le_bytes(read_array(&mut input)?);
                ensure!((target as usize) < nodes, "link target out of range");
                targets.push(target);
            }
            Ok((offsets, targets))
        };
        let (out_offsets, out_targets) = read_rows()?;
        let (in_offsets, in_targets) = read_rows()?;
        let mut titles = Vec::with_capacity(nodes);
        for _ in 0..nodes {
            titles.push(u64::from_le_bytes(read_array(&mut input)?));
        }
        Ok(Some(Self {
            out_offsets,
            out_targets,
            in_offsets,
            in_targets,
            titles,
        }))
    }
}

/// Greedy longest title match over a body: distinct targets, match count, ambiguous matches.
fn scan(id: usize, body: &str, titles: &TitleMap) -> (Vec<u32>, usize, usize) {
    let tokens = terms(body)
        .map(|token| token_hash(&token))
        .collect::<Vec<_>>();
    let mut targets = Vec::new();
    let mut seen = HashSet::new();
    let (mut matches, mut ambiguous) = (0, 0);
    let mut start = 0;
    while start < tokens.len() {
        let mut hash = sequence_hash(&[]);
        let mut best = None;
        for (length, &token) in tokens[start..].iter().take(MAX_TITLE_TOKENS).enumerate() {
            hash = extend(hash, token);
            if let Some(found) = titles.get(&hash) {
                best = Some((length + 1, found));
            }
        }
        let Some((length, found)) = best else {
            start += 1;
            continue;
        };
        start += length;
        matches += 1;
        ambiguous += usize::from(found.len() > 1);
        for &target in found {
            if target as usize != id && targets.len() < MAX_OUT_DEGREE && seen.insert(target) {
                targets.push(target);
            }
        }
    }
    (targets, matches, ambiguous)
}

fn transpose(offsets: &[u64], targets: &[u32], in_degree: &[u64]) -> (Vec<u64>, Vec<u32>) {
    let mut in_offsets = Vec::with_capacity(in_degree.len() + 1);
    in_offsets.push(0);
    for &degree in in_degree {
        in_offsets.push(in_offsets.last().copied().unwrap_or(0) + degree);
    }
    let mut cursor = in_offsets.clone();
    let mut in_targets = vec![0; targets.len()];
    for source in 0..offsets.len() - 1 {
        for &target in &targets[offsets[source] as usize..offsets[source + 1] as usize] {
            in_targets[cursor[target as usize] as usize] = source as u32;
            cursor[target as usize] += 1;
        }
    }
    (in_offsets, in_targets)
}

fn read_array<const N: usize>(input: &mut impl Read) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_split_strip_parentheticals_and_prefer_metadata() {
        assert_eq!(
            split_title("Thriller (album)\n\nThriller is...", None),
            (Some("Thriller (album)"), "Thriller is...")
        );
        assert_eq!(title_tokens("Thriller (album)"), ["thriller"]);
        assert_eq!(
            title_tokens("(I Can't Get No) Satisfaction"),
            ["i", "can", "t", "get", "no", "satisfaction"]
        );
        assert_eq!(split_title("no title here", None), (None, "no title here"));
        assert_eq!(
            split_title("Given\n\nbody", Some("Given")),
            (Some("Given"), "body")
        );
        let long = format!("{}\n\nbody", "x".repeat(300));
        assert_eq!(split_title(&long, None).0, None);
    }

    #[test]
    fn bodies_link_to_the_longest_title_and_links_round_trip() -> Result<()> {
        let passages = [
            (
                Some("Michael Jackson"),
                "Michael Jackson recorded Thriller in Los Angeles.",
            ),
            (Some("Thriller (album)"), "An album by Michael Jackson."),
            (Some("Thriller (film)"), "A film."),
            (Some("Los Angeles"), "A city. Michael Jackson lived here."),
            (Some("The"), "Stopword-only title, mentions Los Angeles."),
            (Some("Common"), "Common word title."),
            (None, "Untitled text about Los Angeles and Jackson."),
        ];
        let (links, stats) =
            Links::build(&passages, |token| if token == "common" { 5000 } else { 1 });
        assert_eq!(stats.titled, 6);
        assert_eq!(stats.dropped_stopword_only, 1);
        assert_eq!(stats.dropped_common_single_token, 1);
        assert_eq!(stats.distinct_titles, 3);
        assert_eq!(stats.ambiguous_titles, 1);
        // Own title excluded by the caller; "Thriller" is ambiguous so both albums are linked.
        assert_eq!(links.outgoing(0), [1, 2, 3]);
        assert_eq!(links.outgoing(1), [0]);
        assert_eq!(links.outgoing(3), [0]);
        assert_eq!(links.outgoing(6), [3]);
        assert_eq!(links.incoming(3), [0, 4, 6]);
        assert_eq!(links.incoming(0), [1, 3]);
        assert_eq!(links.hubs(1), [(3, 3)]);
        // Both "Thriller" passages share one title key; dropped titles have none.
        assert_eq!(links.title_key(1), links.title_key(2));
        assert_ne!(links.title_key(1), 0);
        assert_ne!(links.title_key(0), links.title_key(1));
        assert_eq!([4, 5, 6].map(|id| links.title_key(id)), [0, 0, 0]);

        let directory = tempfile::tempdir()?;
        let path = directory.path().join("index.sqlite.links");
        links.save(&path, "identity-a")?;
        assert_eq!(Links::load(&path, "identity-a")?, Some(links));
        assert!(Links::load(&path, "identity-b")?.is_none());
        assert!(Links::load(&directory.path().join("missing.links"), "identity-a")?.is_none());
        Ok(())
    }
}
