//! Per-field analyzer chains: a tokenizer and token filters, declared in an index's
//! `analyzers` setting and chosen by a mapping's `analyzer` and `search_analyzer`.
//!
//! A field with an analyzer keeps its tokens in the full-text table `loci_analyzed`, one row
//! per document under the document's row ID. SQLite's tokenizer would split or fold the
//! tokens an analyzer makes, so each is stored as one opaque word: the field name and the
//! token in hexadecimal, joined by `x`.
use super::mapping;
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
enum Tokenizer {
    /// Runs of letters and digits.
    Standard,
    Whitespace,
    /// The whole value as one token.
    Keyword,
    /// Split where the pattern matches.
    Pattern(Regex),
}

#[derive(Debug)]
enum Filter {
    Lowercase,
    AsciiFolding,
    /// Each token's leading `min..=max` characters, for search as you type.
    EdgeNgram {
        min: usize,
        max: usize,
    },
    /// Every `min..=max` character run of each token, for typo-tolerant matching.
    Ngram {
        min: usize,
        max: usize,
    },
}

#[derive(Debug)]
pub(super) struct Analyzer {
    tokenizer: Tokenizer,
    filters: Vec<Filter>,
}

/// N-gram filters make at most this many tokens per input token.
const GRAM_LIMIT: usize = 64;

fn bounds(options: &Value) -> Result<(usize, usize)> {
    let read = |key: &str| -> Result<usize> {
        let n = options
            .get(key)
            .and_then(Value::as_u64)
            .with_context(|| format!("n-gram filters need a whole-number {key}"))?;
        Ok(usize::try_from(n)?)
    };
    let (min, max) = (read("min")?, read("max")?);
    ensure!(
        (1..=32).contains(&min) && min <= max && max <= 32,
        "n-gram sizes must satisfy 1 <= min <= max <= 32"
    );
    ensure!(
        options
            .as_object()
            .is_some_and(|o| o.keys().all(|k| k == "min" || k == "max")),
        "n-gram filters take only min and max"
    );
    Ok((min, max))
}

impl Analyzer {
    /// Built-in analyzers, usable without declaring them.
    fn builtin(name: &str) -> Option<Self> {
        Some(match name {
            "standard" => Self {
                tokenizer: Tokenizer::Standard,
                filters: vec![Filter::Lowercase],
            },
            "folding" => Self {
                tokenizer: Tokenizer::Standard,
                filters: vec![Filter::Lowercase, Filter::AsciiFolding],
            },
            "keyword" => Self {
                tokenizer: Tokenizer::Keyword,
                filters: Vec::new(),
            },
            _ => return None,
        })
    }

    fn parse(definition: &Value) -> Result<Self> {
        let object = definition
            .as_object()
            .context("an analyzer must be an object")?;
        ensure!(
            object.keys().all(|k| k == "tokenizer" || k == "filters"),
            "an analyzer takes only tokenizer and filters"
        );
        let tokenizer = match object.get("tokenizer") {
            None => Tokenizer::Standard,
            Some(Value::String(name)) => match name.as_str() {
                "standard" => Tokenizer::Standard,
                "whitespace" => Tokenizer::Whitespace,
                "keyword" => Tokenizer::Keyword,
                other => bail!("unknown tokenizer {other}"),
            },
            Some(Value::Object(pattern)) => {
                let source = pattern
                    .get("pattern")
                    .and_then(Value::as_str)
                    .filter(|_| pattern.len() == 1)
                    .context("a pattern tokenizer is {\"pattern\": \"regex\"}")?;
                Tokenizer::Pattern(Regex::new(source)?)
            }
            Some(_) => bail!("invalid tokenizer"),
        };
        let mut filters = Vec::new();
        for filter in object
            .get("filters")
            .map(|f| f.as_array().context("filters must be a list"))
            .transpose()?
            .into_iter()
            .flatten()
        {
            filters.push(match filter {
                Value::String(name) => match name.as_str() {
                    "lowercase" => Filter::Lowercase,
                    "ascii_folding" => Filter::AsciiFolding,
                    other => bail!("unknown token filter {other}"),
                },
                Value::Object(options) if options.len() == 1 => {
                    let (name, options) = options.iter().next().expect("one entry");
                    let (min, max) = bounds(options)?;
                    match name.as_str() {
                        "edge_ngram" => Filter::EdgeNgram { min, max },
                        "ngram" => Filter::Ngram { min, max },
                        other => bail!("unknown token filter {other}"),
                    }
                }
                _ => bail!("invalid token filter"),
            });
        }
        Ok(Self { tokenizer, filters })
    }

    /// The analyzer `name`: declared in `settings`, or built in.
    pub(super) fn named(settings: &Value, name: &str) -> Result<Self> {
        match settings.get("analyzers").and_then(|a| a.get(name)) {
            Some(definition) => Self::parse(definition),
            None => Self::builtin(name).with_context(|| format!("unknown analyzer {name}")),
        }
    }

    /// Whether the chain makes n-grams, so a match should need several of them.
    pub(super) fn grams(&self) -> bool {
        self.filters
            .iter()
            .any(|f| matches!(f, Filter::Ngram { .. }))
    }

    pub(super) fn analyze(&self, text: &str) -> Vec<String> {
        let mut tokens: Vec<String> = match &self.tokenizer {
            Tokenizer::Standard => text
                .split(|c: char| !c.is_alphanumeric())
                .filter(|t| !t.is_empty())
                .map(str::to_owned)
                .collect(),
            Tokenizer::Whitespace => text.split_whitespace().map(str::to_owned).collect(),
            Tokenizer::Keyword => {
                if text.is_empty() {
                    Vec::new()
                } else {
                    vec![text.to_owned()]
                }
            }
            Tokenizer::Pattern(pattern) => pattern
                .split(text)
                .filter(|t| !t.is_empty())
                .map(str::to_owned)
                .collect(),
        };
        for filter in &self.filters {
            tokens = match filter {
                Filter::Lowercase => tokens.into_iter().map(|t| t.to_lowercase()).collect(),
                Filter::AsciiFolding => tokens.into_iter().map(|t| fold(&t)).collect(),
                Filter::EdgeNgram { min, max } => tokens
                    .into_iter()
                    .flat_map(|t| {
                        let chars: Vec<char> = t.chars().collect();
                        (*min..=(*max).min(chars.len()))
                            .map(move |n| chars[..n].iter().collect::<String>())
                            .collect::<Vec<_>>()
                    })
                    .collect(),
                Filter::Ngram { min, max } => tokens
                    .into_iter()
                    .flat_map(|t| {
                        let chars: Vec<char> = t.chars().collect();
                        let mut grams = Vec::new();
                        for n in *min..=*max {
                            for window in chars.windows(n) {
                                if grams.len() < GRAM_LIMIT {
                                    grams.push(window.iter().collect::<String>());
                                }
                            }
                        }
                        grams
                    })
                    .collect(),
            };
        }
        tokens.retain(|t| !t.is_empty());
        tokens
    }
}

/// Latin letters with diacritics folded to ASCII, for Latin-1 and Latin Extended-A.
fn fold(token: &str) -> String {
    const FROM: &str = "ÀÁÂÃÄÅàáâãäåĀāĂăĄąÇçĆćĈĉĊċČčĎďĐđÈÉÊËèéêëĒēĔĕĖėĘęĚěĜĝĞğĠġĢģĤĥĦħÌÍÎÏìíîïĨĩĪīĬĭĮįİıĴĵĶķĹĺĻļĽľĿŀŁłÑñŃńŅņŇňÒÓÔÕÖØòóôõöøŌōŎŏŐőŔŕŖŗŘřŚśŜŝŞşŠšŢţŤťŦŧÙÚÛÜùúûüŨũŪūŬŭŮůŰűŲųŴŵÝýÿŶŷŸŹźŻżŽž";
    const TO: &str = "AAAAAAaaaaaaAaAaAaCcCcCcCcCcDdDdEEEEeeeeEeEeEeEeEeGgGgGgGgHhHhIIIIiiiiIiIiIiIiIiJjKkLlLlLlLlLlNnNnNnNnOOOOOOooooooOoOoOoRrRrRrSsSsSsSsTtTtTtUUUUuuuuUuUuUuUuUuUuWwYyyYyYZzZzZz";
    token
        .chars()
        .flat_map(|c| -> Vec<char> {
            match c {
                'Æ' => vec!['A', 'E'],
                'æ' => vec!['a', 'e'],
                'Œ' => vec!['O', 'E'],
                'œ' => vec!['o', 'e'],
                'ß' => vec!['s', 's'],
                'Þ' => vec!['T', 'h'],
                'þ' => vec!['t', 'h'],
                c => vec![
                    FROM.chars()
                        .position(|f| f == c)
                        .and_then(|at| TO.chars().nth(at))
                        .unwrap_or(c),
                ],
            }
        })
        .collect()
}

/// One stored word for `token` of field `field`.
pub(super) fn word(field: &str, token: &str) -> String {
    format!(
        "{}x{}",
        crate::hex(field.as_bytes()),
        crate::hex(token.as_bytes())
    )
}

/// The analyzer names a mapping declares: `analyzer`, and `search_analyzer` or else the same.
fn names(declaration: &Value) -> Option<(&str, &str)> {
    let index = declaration.get("analyzer")?.as_str()?;
    let search = declaration
        .get("search_analyzer")
        .and_then(Value::as_str)
        .unwrap_or(index);
    Some((index, search))
}

/// Check the `analyzers` setting and every analyzer a mapping names.
pub(super) fn validate(settings: &Value) -> Result<()> {
    if let Some(analyzers) = settings.get("analyzers") {
        let analyzers = analyzers
            .as_object()
            .context("analyzers must be an object")?;
        for (name, definition) in analyzers {
            ensure!(!name.is_empty(), "empty analyzer name");
            Analyzer::parse(definition).with_context(|| format!("analyzer {name}"))?;
        }
    }
    for (field, declaration) in settings
        .get("mappings")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
    {
        if declaration.get("analyzer").is_none() && declaration.get("search_analyzer").is_none() {
            continue;
        }
        let (kind, _) = mapping::kind(declaration)?;
        ensure!(
            matches!(kind, "keyword" | "text"),
            "only keyword and text fields take analyzers"
        );
        ensure!(
            !field.contains('*'),
            "a pattern mapping cannot take an analyzer"
        );
        let (index, search) =
            names(declaration).with_context(|| format!("field {field} needs an analyzer"))?;
        Analyzer::named(settings, index)?;
        Analyzer::named(settings, search)?;
    }
    Ok(())
}

/// The fields of `fields` with an analyzer, and the stored words their values make.
pub(super) fn words(
    settings: &Value,
    fields: &BTreeMap<String, Value>,
) -> Result<BTreeSet<String>> {
    let mut words = BTreeSet::new();
    for (field, value) in fields {
        let Some((index, _)) = mapping::declaration(settings, field).and_then(names) else {
            continue;
        };
        let analyzer = Analyzer::named(settings, index)?;
        let values = value
            .as_array()
            .map_or(std::slice::from_ref(value), Vec::as_slice);
        for text in values.iter().filter_map(Value::as_str) {
            for token in analyzer.analyze(text) {
                words.insert(word(field, &token));
            }
        }
    }
    Ok(words)
}

/// For each analyzed field: the query's tokens from its search analyzer, and its index
/// analyzer for ranking.
pub(super) fn query(settings: &Value, text: &str) -> Result<Vec<Query>> {
    let mut fields = Vec::new();
    for field in declared_fields(settings) {
        let Some((index, search)) = mapping::declaration(settings, &field).and_then(names) else {
            continue;
        };
        let search = Analyzer::named(settings, search)?;
        let tokens: BTreeSet<String> = search.analyze(text).into_iter().collect();
        if !tokens.is_empty() {
            fields.push(Query {
                grams: search.grams(),
                index: Analyzer::named(settings, index)?,
                field,
                tokens,
            });
        }
    }
    Ok(fields)
}

/// A query's tokens for one analyzed field, and the analyzer that indexed the field.
pub(super) struct Query {
    pub field: String,
    pub index: Analyzer,
    pub tokens: BTreeSet<String>,
    /// The search analyzer makes n-grams: a match needs at least half of them.
    pub grams: bool,
}

impl Query {
    /// How many of the query's tokens a document must hold to match.
    pub(super) fn needed(&self) -> usize {
        if self.grams {
            // Half: one swapped pair of letters breaks up to three trigrams of a short word.
            self.tokens.len().div_ceil(2).max(1)
        } else {
            1
        }
    }
}

/// The fields `settings` maps with an analyzer by name, without patterns.
pub(super) fn declared_fields(settings: &Value) -> BTreeSet<String> {
    settings
        .get("mappings")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter(|(name, declaration)| !name.contains('*') && names(declaration).is_some())
        .map(|(name, _)| name.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chains_tokenize_fold_and_make_grams() {
        let settings = json!({"analyzers":{
            "grams":{"filters":["lowercase","ascii_folding",{"ngram":{"min":3,"max":3}}]},
            "prefixes":{"tokenizer":"whitespace","filters":["lowercase",{"edge_ngram":{"min":2,"max":4}}]},
            "codes":{"tokenizer":{"pattern":"[-/]"},"filters":["lowercase"]},
        }});
        let run = |name: &str, text: &str| Analyzer::named(&settings, name).unwrap().analyze(text);
        assert_eq!(run("grams", "Crème"), ["cre", "rem", "eme"]);
        assert_eq!(
            run("prefixes", "Lantern LED"),
            ["la", "lan", "lant", "le", "led"]
        );
        assert_eq!(run("codes", "LMP-201/B"), ["lmp", "201", "b"]);
        assert_eq!(run("keyword", "LMP-201"), ["LMP-201"]);
        assert_eq!(run("folding", "Straße Æble"), ["strasse", "aeble"]);
        assert!(Analyzer::named(&settings, "grams").unwrap().grams());
        assert!(
            validate(&json!({"mappings":{"s*":{"type":"text","analyzer":"standard"}}})).is_err()
        );
        assert!(Analyzer::named(&settings, "missing").is_err());
    }

    #[test]
    fn settings_reject_unknown_parts() {
        let bad = [
            json!({"analyzers":{"a":{"tokenizer":"nope"}}}),
            json!({"analyzers":{"a":{"filters":[{"ngram":{"min":4,"max":2}}]}}}),
            json!({"analyzers":{"a":{"filters":["stem"]}}}),
            json!({"mappings":{"title":{"type":"text","analyzer":"missing"}}}),
            json!({"mappings":{"price":{"type":"number","analyzer":"standard"}}}),
        ];
        for settings in bad {
            assert!(validate(&settings).is_err(), "{settings}");
        }
        assert!(
            validate(&json!({"mappings":{"title":{"type":"text","analyzer":"folding"}}})).is_ok()
        );
    }
}
