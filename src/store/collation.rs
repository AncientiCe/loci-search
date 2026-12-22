//! Sorting text by a language's rules: a `keyword` or `text` mapping with a `collation`,
//! such as `{"type": "keyword", "collation": "de"}`, sorts as the Unicode Collation
//! Algorithm orders it for that locale, not by code point.
//!
//! The field index stores each value's sort key, in hexadecimal, under the name
//! [`key_field`] gives, so a listing walks a collated order like any other. Filters and
//! facets still read the values themselves.
use super::mapping;
use anyhow::{Context, Result, ensure};
use icu_collator::options::CollatorOptions;
use icu_collator::{Collator, CollatorBorrowed};
use icu_locale_core::Locale;
use serde_json::Value;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write;

fn collator(locale: &str) -> Result<CollatorBorrowed<'static>> {
    let parsed: Locale = locale
        .parse()
        .with_context(|| format!("invalid collation locale {locale}"))?;
    Collator::try_new(parsed.into(), CollatorOptions::default())
        .with_context(|| format!("no collation for locale {locale}"))
}

/// Run `with` on the collator of a validated `locale`, which is built once per thread.
fn cached<T>(locale: &str, with: impl FnOnce(&CollatorBorrowed<'static>) -> T) -> Option<T> {
    thread_local! {
        static COLLATORS: RefCell<HashMap<String, CollatorBorrowed<'static>>> =
            RefCell::default();
    }
    COLLATORS.with_borrow_mut(|collators| {
        if !collators.contains_key(locale) {
            collators.insert(locale.to_owned(), collator(locale).ok()?);
        }
        collators.get(locale).map(with)
    })
}

/// Check the `collation` of a mapping, if it has one.
pub(super) fn validate(declaration: &Value) -> Result<()> {
    if let Some(properties) = mapping::nested(declaration) {
        ensure!(
            properties.values().all(|p| p.get("collation").is_none()),
            "a nested property cannot have a collation"
        );
    }
    let Some(locale) = declaration.get("collation") else {
        return Ok(());
    };
    let (kind, array) = mapping::kind(declaration)?;
    ensure!(
        matches!(kind, "keyword" | "text") && !array,
        "only a single keyword or text field can have a collation"
    );
    collator(locale.as_str().context("collation must be a locale name")?)?;
    Ok(())
}

/// The locale the mapped field `field` sorts by.
pub(super) fn locale<'a>(settings: &'a Value, field: &str) -> Option<&'a str> {
    mapping::declaration(settings, field)?
        .get("collation")?
        .as_str()
}

pub(super) fn compare(locale: &str, a: &str, b: &str) -> Ordering {
    cached(locale, |collator| collator.compare(a, b)).unwrap_or_else(|| a.cmp(b))
}

/// Text that sorts by code point as `value` sorts in `locale`.
pub(super) fn sort_key(locale: &str, value: &str) -> String {
    let mut key = Vec::new();
    cached(locale, |collator| {
        let Ok(()) = collator.write_sort_key_to(value, &mut key);
    });
    let mut text = String::with_capacity(key.len() * 2);
    for byte in key {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// The stored name of the rows that hold the sort keys of `field`.
pub(super) fn key_field(field: &str) -> String {
    format!("{field}{}collation", mapping::PAIR)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Catalog;
    use serde_json::json;

    fn sorted(locale: &str, words: &[&str]) -> String {
        let mut words = words.to_vec();
        words.sort_by(|a, b| compare(locale, a, b));
        let mut by_key = words.clone();
        by_key.sort_by_key(|word| sort_key(locale, word));
        assert_eq!(words, by_key, "{locale}");
        words.join(" ")
    }

    #[test]
    fn each_locale_orders_words_its_own_way() {
        let words = ["Zebra", "öl", "apfel", "Öl", "ofen", "Äpfel", "zoo", "ost"];
        assert_eq!(sorted("de", &words), "apfel Äpfel ofen öl Öl ost Zebra zoo");
        assert_eq!(sorted("sv", &words), "apfel ofen ost Zebra zoo Äpfel öl Öl");
        assert_eq!(
            sorted(
                "ro",
                &[
                    "țară", "tzar", "tare", "șal", "sus", "înalt", "iz", "ăla", "az"
                ]
            ),
            "az ăla iz înalt sus șal tare tzar țară"
        );
        assert_eq!(sorted("en-u-kn", &["size 10", "size 9"]), "size 9 size 10");
    }

    #[test]
    fn a_collation_is_checked_when_the_index_is_created() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let catalog = Catalog::open(dir.path().join("catalog.sqlite"))?;
        for (n, (mapping, valid)) in [
            (json!({"type": "keyword", "collation": "de"}), true),
            (
                json!({"type": "text", "collation": "de-u-co-phonebk"}),
                true,
            ),
            (
                json!({"type": "keyword", "collation": "not a locale"}),
                false,
            ),
            (json!({"type": "keyword", "collation": 7}), false),
            (json!({"type": "keyword[]", "collation": "de"}), false),
            (json!({"type": "integer", "collation": "de"}), false),
            (
                json!({"type": "nested", "properties":
                    {"value": {"type": "keyword", "collation": "de"}}}),
                false,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let settings = json!({"mappings": {"title": mapping}});
            let created = catalog.create_index_with_settings(&format!("i{n}"), &settings);
            assert_eq!(created.is_ok(), valid, "{settings}");
        }
        Ok(())
    }
}
