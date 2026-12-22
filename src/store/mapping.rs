use super::{Document, StreamPolicy, stream};
use anyhow::{Result, bail, ensure};
use serde_json::Value;

/// Separates the parts of a nested pair row's field name; see `fields::pair_field`.
pub(super) const PAIR: char = '\u{1}';

pub(super) fn kind(declaration: &Value) -> Result<(&str, bool)> {
    let (raw, array) = if let Some(name) = declaration.as_str() {
        (name, false)
    } else {
        let object = declaration
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("invalid field mapping"))?;
        ensure!(
            object.keys().all(|k| matches!(
                k.as_str(),
                "type" | "array" | "properties" | "analyzer" | "search_analyzer" | "collation"
            )),
            "unknown field mapping option"
        );
        if let Some(properties) = object.get("properties") {
            ensure!(
                object.get("type").and_then(Value::as_str) == Some("nested"),
                "only a nested mapping has properties"
            );
            let properties = properties
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("nested properties must be an object"))?;
            for (name, declaration) in properties {
                ensure!(
                    !name.is_empty() && !name.contains(PAIR),
                    "invalid nested property name"
                );
                let (kind, _) = kind(declaration)?;
                ensure!(kind != "nested", "nested mappings do not nest");
            }
        }
        let array = match object.get("array") {
            Some(v) => v
                .as_bool()
                .ok_or_else(|| anyhow::anyhow!("array flag must be boolean"))?,
            None => false,
        };
        (
            object
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("mapping needs type"))?,
            array,
        )
    };
    let (name, array) = raw
        .strip_suffix("[]")
        .map_or((raw, array), |base| (base, true));
    ensure!(
        matches!(
            name,
            "keyword" | "text" | "number" | "integer" | "boolean" | "date" | "nested"
        ),
        "unknown field mapping {name}"
    );
    ensure!(
        name != "nested"
            || declaration
                .get("properties")
                .is_some_and(serde_json::Value::is_object),
        "a nested mapping needs properties"
    );
    // A nested field always holds a list of objects.
    Ok((name, array || name == "nested"))
}

/// The property declarations of a nested mapping, as mappings of their own.
pub(super) fn nested(declaration: &Value) -> Option<&serde_json::Map<String, Value>> {
    (declaration.get("type")?.as_str()? == "nested")
        .then(|| declaration.get("properties")?.as_object())
        .flatten()
}

/// Settings whose mappings are the nested field `path`'s properties, so a filter inside it
/// is checked and indexed like one over top-level fields.
pub(super) fn nested_settings(settings: &Value, path: &str) -> Option<Value> {
    let properties = nested(declaration(settings, path)?)?;
    Some(serde_json::json!({ "mappings": properties }))
}

pub(super) fn validate_settings(settings: &Value) -> Result<()> {
    if let Some(visibility) = settings.get("default_visibility") {
        ensure!(
            matches!(visibility.as_str(), Some("private" | "public")),
            "invalid default_visibility"
        );
    }
    if let Some(mappings) = settings.get("mappings") {
        let fields = mappings
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("mappings must be an object"))?;
        for (field, declaration) in fields {
            ensure!(!field.is_empty(), "empty mapped field");
            kind(declaration)?;
            super::collation::validate(declaration)?;
        }
    }
    if let Some(profile) = settings.get("retrieval_profile") {
        ensure!(
            profile.as_str() == Some("palace"),
            "retrieval_profile must be palace"
        );
    }
    super::analysis::validate(settings)?;
    StreamPolicy::from_settings(settings)?;
    Ok(())
}

/// Whether `name` matches `pattern`, where each `*` stands for any run of characters.
fn glob(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or_default();
    let Some(mut rest) = name.strip_prefix(first) else {
        return false;
    };
    let parts: Vec<_> = parts.collect();
    let Some((last, middle)) = parts.split_last() else {
        return rest.is_empty();
    };
    for part in middle {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.len() >= last.len() && rest.ends_with(last)
}

/// The declaration that governs `field`: its own entry in `mappings`, else the longest
/// pattern with `*` that matches it, the first in name order among equally long ones.
/// A pattern such as `stock.*` types fields that are created by their first write.
pub(super) fn declaration<'a>(settings: &'a Value, field: &str) -> Option<&'a Value> {
    let mappings = settings.get("mappings")?.as_object()?;
    if let Some(declaration) = mappings.get(field) {
        return Some(declaration);
    }
    mappings
        .iter()
        .filter(|(pattern, _)| pattern.contains('*') && glob(pattern, field))
        .max_by(|(a, _), (b, _)| a.len().cmp(&b.len()).then_with(|| b.cmp(a)))
        .map(|(_, declaration)| declaration)
}

pub(super) fn validate_document(settings: &Value, doc: &Document) -> Result<()> {
    for (field, value) in &doc.fields {
        let Some(declaration) = declaration(settings, field) else {
            continue;
        };
        let (name, array) = kind(declaration)?;
        let values = if array {
            value
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("field {field} must be an array"))?
                .as_slice()
        } else {
            std::slice::from_ref(value)
        };
        if name == "nested" {
            let properties =
                nested(declaration).ok_or_else(|| anyhow::anyhow!("invalid nested mapping"))?;
            let inner = serde_json::json!({ "mappings": properties });
            for v in values {
                let object = v
                    .as_object()
                    .ok_or_else(|| anyhow::anyhow!("field {field} must hold objects"))?;
                let item = Document {
                    id: String::new(),
                    revision: String::new(),
                    text: String::new(),
                    fields: object.clone().into_iter().collect(),
                    readers: Vec::new(),
                    embed: true,
                };
                validate_document(&inner, &item)
                    .map_err(|error| anyhow::anyhow!("in {field}: {error}"))?;
            }
            continue;
        }
        for v in values {
            let valid = match name {
                "keyword" | "text" => v.is_string(),
                "number" => v.is_number(),
                "integer" => v.is_i64() || v.is_u64(),
                "boolean" => v.is_boolean(),
                // The field index keeps dates as seconds that jiff can represent.
                "date" => {
                    stream::timestamp(v).is_ok_and(|t| jiff::Timestamp::from_second(t).is_ok())
                }
                _ => false,
            };
            if !valid {
                bail!("field {field} does not match declared type {name}");
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{declaration, glob};
    use serde_json::json;

    #[test]
    fn patterns_match_runs_of_characters() {
        assert!(glob("stock.*", "stock.berlin"));
        assert!(glob("stock.*", "stock."));
        assert!(!glob("stock.*", "stock"));
        assert!(glob("*.price", "eu.price"));
        assert!(glob("a*b*c", "abc"));
        assert!(glob("a*b*c", "a-b-b-c"));
        assert!(!glob("a*b*c", "acb"));
        assert!(!glob("ab*ba", "aba"));
        assert!(glob("*", ""));
    }

    #[test]
    fn a_field_takes_its_own_mapping_then_the_longest_pattern() {
        let settings = json!({"mappings":{
            "stock.berlin":"keyword",
            "stock.*":"integer",
            "*":"text",
            "s*":"boolean",
        }});
        let kind = |field| declaration(&settings, field).cloned();
        assert_eq!(kind("stock.berlin"), Some(json!("keyword")));
        assert_eq!(kind("stock.paris"), Some(json!("integer")));
        assert_eq!(kind("size"), Some(json!("boolean")));
        assert_eq!(kind("title"), Some(json!("text")));
        assert_eq!(declaration(&json!({}), "title"), None);
    }
}
