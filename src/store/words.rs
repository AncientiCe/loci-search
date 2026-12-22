//! The words of a catalog's text, as scoring, postings, highlights and synonyms see them.
//!
//! They are the words SQLite's full-text index keeps (its `unicode61` tokenizer), which finds
//! the documents when every match is read: lowercase, and without the accent of a Latin
//! letter that has one. "Pokémon" and "pokemon" are therefore one word, found and scored
//! alike. Letters SQLite leaves alone, such as "ß", "й" or the doubly accented "ế", stay.

/// The words of `text` in order.
pub(super) fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    spans(text).map(|(_, _, word)| word)
}

/// The words of `text` with the byte offsets they start and end at.
pub(super) fn spans(text: &str) -> impl Iterator<Item = (usize, usize, String)> + '_ {
    let mut chars = text.char_indices().peekable();
    std::iter::from_fn(move || {
        let start = loop {
            let &(at, c) = chars.peek()?;
            if c.is_alphanumeric() {
                break at;
            }
            chars.next();
        };
        let mut word = String::new();
        let mut end = start;
        while let Some((at, c)) = chars.next_if(|(_, c)| c.is_alphanumeric() || mark(*c)) {
            end = at + c.len_utf8();
            if c.is_ascii() {
                word.push(c.to_ascii_lowercase());
            } else {
                word.extend(c.to_lowercase().filter(|c| !mark(*c)).map(fold));
            }
        }
        Some((start, end, word))
    })
}

/// A combining accent, which joins the letter before it and is dropped.
fn mark(c: char) -> bool {
    matches!(
        c,
        '\u{300}'..='\u{304}'
            | '\u{306}'..='\u{30c}'
            | '\u{30f}'
            | '\u{311}'
            | '\u{31b}'
            | '\u{323}'..='\u{328}'
            | '\u{32d}'
            | '\u{32e}'
            | '\u{330}'
            | '\u{331}'
    )
}

/// A lowercase letter as the full-text index stores it.
fn fold(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' | 'ǎ' | 'ȁ' | 'ȃ' | 'ȧ' | 'ḁ' | 'ạ'
        | 'ả' => 'a',
        'ḃ' | 'ḅ' | 'ḇ' => 'b',
        'ç' | 'ć' | 'ĉ' | 'ċ' | 'č' => 'c',
        'ď' | 'ḋ' | 'ḍ' | 'ḏ' | 'ḑ' | 'ḓ' => 'd',
        'è' | 'é' | 'ê' | 'ë' | 'ē' | 'ĕ' | 'ė' | 'ę' | 'ě' | 'ȅ' | 'ȇ' | 'ȩ' | 'ḙ' | 'ḛ' | 'ẹ'
        | 'ẻ' | 'ẽ' => 'e',
        'ḟ' => 'f',
        'ĝ' | 'ğ' | 'ġ' | 'ģ' | 'ǧ' | 'ǵ' | 'ḡ' => 'g',
        'ĥ' | 'ȟ' | 'ḣ' | 'ḥ' | 'ḧ' | 'ḩ' | 'ḫ' | 'ẖ' => 'h',
        'ì' | 'í' | 'î' | 'ï' | 'ĩ' | 'ī' | 'ĭ' | 'į' | 'ǐ' | 'ȉ' | 'ȋ' | 'ḭ' | 'ỉ' | 'ị' => {
            'i'
        }
        'ĵ' | 'ǰ' => 'j',
        'ķ' | 'ǩ' | 'ḱ' | 'ḳ' | 'ḵ' => 'k',
        'ĺ' | 'ļ' | 'ľ' | 'ḷ' | 'ḻ' | 'ḽ' => 'l',
        'ḿ' | 'ṁ' | 'ṃ' => 'm',
        'ñ' | 'ń' | 'ņ' | 'ň' | 'ǹ' | 'ṅ' | 'ṇ' | 'ṉ' | 'ṋ' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ŏ' | 'ő' | 'ơ' | 'ǒ' | 'ǫ' | 'ȍ' | 'ȏ' | 'ȯ' | 'ọ'
        | 'ỏ' => 'o',
        'ṕ' | 'ṗ' => 'p',
        'ŕ' | 'ŗ' | 'ř' | 'ȑ' | 'ȓ' | 'ṙ' | 'ṛ' | 'ṟ' => 'r',
        'ś' | 'ŝ' | 'ş' | 'š' | 'ș' | 'ṡ' | 'ṣ' | 'ſ' | 'ẛ' => 's',
        'ţ' | 'ť' | 'ț' | 'ṫ' | 'ṭ' | 'ṯ' | 'ṱ' | 'ẗ' => 't',
        'ù' | 'ú' | 'û' | 'ü' | 'ũ' | 'ū' | 'ŭ' | 'ů' | 'ű' | 'ų' | 'ư' | 'ǔ' | 'ȕ' | 'ȗ' | 'ṳ'
        | 'ṵ' | 'ṷ' | 'ụ' | 'ủ' => 'u',
        'ṽ' | 'ṿ' => 'v',
        'ŵ' | 'ẁ' | 'ẃ' | 'ẅ' | 'ẇ' | 'ẉ' | 'ẘ' => 'w',
        'ẋ' | 'ẍ' => 'x',
        'ý' | 'ÿ' | 'ŷ' | 'ȳ' | 'ẏ' | 'ẙ' | 'ỳ' | 'ỵ' | 'ỷ' | 'ỹ' => 'y',
        'ź' | 'ż' | 'ž' | 'ẑ' | 'ẓ' | 'ẕ' => 'z',
        'ϐ' => 'β',
        'ϵ' => 'ε',
        'ϑ' => 'θ',
        'ι' => 'ι',
        'ϰ' => 'κ',
        'µ' => 'μ',
        'ϖ' => 'π',
        'ϱ' => 'ρ',
        'ς' => 'σ',
        'ϕ' => 'φ',
        c => c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letters_fold_as_the_full_text_index_folds_them() -> anyhow::Result<()> {
        let db = rusqlite::Connection::open_in_memory()?;
        db.execute_batch(
            "CREATE VIRTUAL TABLE t USING fts5(x, tokenize='unicode61');
             CREATE VIRTUAL TABLE v USING fts5vocab(t, 'instance');",
        )?;
        {
            let mut insert = db.prepare("INSERT INTO t(rowid, x) VALUES (?1, ?2)")?;
            for c in ('\u{80}'..=char::MAX).filter(|c| c.is_alphanumeric() || mark(*c)) {
                insert.execute((c as u32, format!("a{c}b")))?;
            }
        }
        let mut rows = db.prepare("SELECT doc, term FROM v WHERE term LIKE 'a%b'")?;
        let mut rows = rows.query([])?;
        let mut folded = 0;
        while let Some(row) = rows.next()? {
            let c = char::from_u32(row.get(0)?).unwrap();
            let stored: String = row.get(1)?;
            let ours: Vec<String> = words(&format!("a{c}b")).collect();
            // SQLite knows fewer capitals than Rust and keeps those as they are.
            if stored != format!("a{c}b") {
                assert_eq!(ours, [stored], "{c:?}");
                folded += 1;
            } else if !c.is_uppercase() {
                assert_eq!(ours, [stored], "{c:?}");
            }
        }
        assert!(folded > 1000, "only {folded} characters fold");
        Ok(())
    }

    #[test]
    fn spans_cover_combining_accents() {
        let text = "Cafe\u{301} \u{301}noir, \u{c9}T\u{c9}";
        let found: Vec<_> = spans(text)
            .map(|(start, end, word)| (&text[start..end], word))
            .collect();
        let expected = [
            ("Cafe\u{301}", "cafe"),
            ("noir", "noir"),
            ("\u{c9}T\u{c9}", "ete"),
        ];
        assert_eq!(found, expected.map(|(span, word)| (span, word.to_owned())));
    }
}
