//! Reads the Parquet files ESCI is published as: flat columns of strings and 64-bit integers,
//! in version 1 data pages, plain or dictionary encoded, uncompressed or compressed with
//! Snappy. Anything else in a file is an error.
//!
//! See the [file format](https://parquet.apache.org/docs/file-format/) and the
//! [Snappy format](https://github.com/google/snappy/blob/main/format_description.txt).
use anyhow::{Context, Result, bail, ensure};
use std::{
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    ops::Range,
    path::Path,
};

const MAGIC: &[u8] = b"PAR1";
const INT64: i64 = 2;
const BYTE_ARRAY: i64 = 6;
const PLAIN: i64 = 0;
const PLAIN_DICTIONARY: i64 = 2;
const RLE: i64 = 3;
const RLE_DICTIONARY: i64 = 8;

/// Structures in a file's metadata nest a few levels deep; more means a damaged file.
const MAX_DEPTH: usize = 16;

/// Calls `visit` with each row of a file whose first columns are, in order, `columns`.
/// Later columns are not read.
pub fn rows(
    path: &Path,
    columns: &[&str],
    visit: &mut dyn FnMut(&Row) -> Result<()>,
) -> Result<()> {
    read(path, columns, visit).with_context(|| format!("read {}", path.display()))
}

fn read(path: &Path, columns: &[&str], visit: &mut dyn FnMut(&Row) -> Result<()>) -> Result<()> {
    let metadata = footer(&mut File::open(path)?)?;
    let schema = metadata.field(2)?.list()?;
    let leaves = schema.get(1..).context("empty schema")?;
    let names = leaves
        .iter()
        .map(|leaf| leaf.field(4)?.text())
        .collect::<Result<Vec<_>>>()?;
    ensure!(names.starts_with(columns), "unexpected columns {names:?}");
    for group in metadata.field(4)?.list()? {
        let count = group.field(3)?.number()?;
        let chunks = group.field(1)?.list()?;
        let mut row = Row {
            columns: columns
                .iter()
                .enumerate()
                .map(|(at, name)| {
                    let chunk = chunks.get(at).context("missing column chunk")?;
                    Column::open(path, &leaves[at], chunk.field(3)?, count)
                        .with_context(|| format!("column {name}"))
                })
                .collect::<Result<_>>()?,
        };
        for _ in 0..count {
            for (column, name) in row.columns.iter_mut().zip(columns) {
                column.advance().with_context(|| format!("column {name}"))?;
            }
            visit(&row)?;
        }
    }
    Ok(())
}

fn footer(file: &mut File) -> Result<Thrift> {
    let size = file.metadata()?.len();
    ensure!(size >= 12, "not a Parquet file");
    let mut tail = [0; 8];
    file.seek(SeekFrom::End(-8))?;
    file.read_exact(&mut tail)?;
    ensure!(&tail[4..] == MAGIC, "not a Parquet file");
    let length = u64::from(u32::from_le_bytes(tail[..4].try_into()?));
    ensure!(length <= size - 12, "metadata longer than the file");
    file.seek(SeekFrom::Start(size - 8 - length))?;
    Thrift::structure(&mut BufReader::new(file.take(length)), 0)
}

/// One row, valid until the next is read.
pub struct Row {
    columns: Vec<Column>,
}

impl Row {
    /// A string column, or `None` when it is null.
    pub fn string(&self, column: usize) -> Result<Option<&str>> {
        let column = &self.columns[column];
        let bytes = match &column.current {
            Slot::Null => return Ok(None),
            Slot::Page(range) => &column.page[range.clone()],
            Slot::Dictionary(range) => &column.dictionary_page[range.clone()],
            Slot::Number(_) => bail!("a number where a string was expected"),
        };
        Ok(Some(std::str::from_utf8(bytes)?))
    }

    /// An integer column, or `None` when it is null.
    pub fn number(&self, column: usize) -> Result<Option<i64>> {
        match self.columns[column].current {
            Slot::Null => Ok(None),
            Slot::Number(number) => Ok(Some(number)),
            _ => bail!("a string where a number was expected"),
        }
    }
}

/// A value, or where its bytes are.
#[derive(Clone)]
enum Slot {
    Null,
    Number(i64),
    Page(Range<usize>),
    Dictionary(Range<usize>),
}

/// One column of a row group, read a page at a time.
struct Column {
    input: BufReader<File>,
    kind: i64,
    optional: bool,
    snappy: bool,
    /// Values in the pages not read yet.
    unread: i64,
    dictionary_page: Vec<u8>,
    dictionary: Vec<Slot>,
    page: Vec<u8>,
    slots: std::vec::IntoIter<Slot>,
    current: Slot,
}

impl Column {
    fn open(path: &Path, leaf: &Thrift, metadata: &Thrift, rows: i64) -> Result<Self> {
        let kind = metadata.field(1)?.number()?;
        ensure!(
            matches!(kind, INT64 | BYTE_ARRAY),
            "unsupported type {kind}"
        );
        let optional = match leaf.field(3)?.number()? {
            0 => false,
            1 => true,
            _ => bail!("repeated columns are unsupported"),
        };
        let snappy = match metadata.field(4)?.number()? {
            0 => false,
            1 => true,
            codec => bail!("unsupported compression {codec}"),
        };
        let unread = metadata.field(5)?.number()?;
        ensure!(unread == rows, "{unread} values for {rows} rows");
        let mut start = metadata.field(9)?.number()?;
        if let Ok(dictionary) = metadata.field(11) {
            start = start.min(dictionary.number()?);
        }
        let mut input = BufReader::with_capacity(1 << 16, File::open(path)?);
        input.seek(SeekFrom::Start(start.try_into()?))?;
        Ok(Self {
            input,
            kind,
            optional,
            snappy,
            unread,
            dictionary_page: Vec::new(),
            dictionary: Vec::new(),
            page: Vec::new(),
            slots: Vec::new().into_iter(),
            current: Slot::Null,
        })
    }

    fn advance(&mut self) -> Result<()> {
        loop {
            if let Some(slot) = self.slots.next() {
                self.current = slot;
                return Ok(());
            }
            ensure!(self.unread > 0, "fewer values than rows");
            self.next_page()?;
        }
    }

    fn next_page(&mut self) -> Result<()> {
        let header = Thrift::structure(&mut self.input, 0)?;
        let stored = bytes(&mut self.input, header.field(3)?.number()?.try_into()?)?;
        let size: usize = header.field(2)?.number()?.try_into()?;
        let page = if self.snappy {
            unsnap(&stored)?
        } else {
            stored
        };
        ensure!(page.len() == size, "a page of the wrong size");
        match header.field(1)?.number()? {
            0 => self.data_page(page, header.field(5)?),
            2 => {
                let header = header.field(7)?;
                let encoding = header.field(2)?.number()?;
                ensure!(
                    matches!(encoding, PLAIN | PLAIN_DICTIONARY),
                    "unsupported dictionary encoding {encoding}"
                );
                let count = header.field(1)?.number()?;
                let mut input = Input::new(&page);
                self.dictionary = (0..count)
                    .map(|_| plain(&mut input, self.kind, Slot::Dictionary))
                    .collect::<Result<_>>()?;
                self.dictionary_page = page;
                Ok(())
            }
            kind => bail!("unsupported page type {kind}"),
        }
    }

    fn data_page(&mut self, page: Vec<u8>, header: &Thrift) -> Result<()> {
        let count = header.field(1)?.number()?;
        ensure!(
            (0..=self.unread).contains(&count),
            "more values than the column holds"
        );
        self.unread -= count;
        let count = usize::try_from(count)?;
        let mut input = Input::new(&page);
        let present = if self.optional {
            let encoding = header.field(3)?.number()?;
            ensure!(encoding == RLE, "unsupported level encoding {encoding}");
            let length = input.u32()?;
            hybrid(&mut Input::new(input.slice(length)?), 1, count)?
        } else {
            vec![1; count]
        };
        let values = present.iter().filter(|&&level| level == 1).count();
        let mut values = match header.field(2)?.number()? {
            PLAIN => (0..values)
                .map(|_| plain(&mut input, self.kind, Slot::Page))
                .collect::<Result<Vec<_>>>()?,
            PLAIN_DICTIONARY | RLE_DICTIONARY if values == 0 => Vec::new(),
            PLAIN_DICTIONARY | RLE_DICTIONARY => {
                let width = input.byte()?;
                hybrid(&mut input, width, values)?
                    .into_iter()
                    .map(|at| {
                        self.dictionary
                            .get(at as usize)
                            .cloned()
                            .context("a value missing from the dictionary")
                    })
                    .collect::<Result<_>>()?
            }
            encoding => bail!("unsupported encoding {encoding}"),
        }
        .into_iter();
        self.slots = present
            .into_iter()
            .map(|level| match level {
                1 => values.next().unwrap_or(Slot::Null),
                _ => Slot::Null,
            })
            .collect::<Vec<_>>()
            .into_iter();
        self.page = page;
        Ok(())
    }
}

/// The next plainly encoded value.
fn plain(input: &mut Input, kind: i64, slot: fn(Range<usize>) -> Slot) -> Result<Slot> {
    if kind == INT64 {
        return Ok(Slot::Number(i64::from_le_bytes(
            input.slice(8)?.try_into()?,
        )));
    }
    let length = input.u32()?;
    let start = input.at;
    input.slice(length)?;
    Ok(slot(start..input.at))
}

/// `count` integers of `width` bits, as runs of one repeated value and of packed values.
fn hybrid(input: &mut Input, width: u8, count: usize) -> Result<Vec<u32>> {
    ensure!(width <= 32, "integers of {width} bits");
    let mut values = Vec::new();
    while values.len() < count {
        let header = usize::try_from(varint(input)?)?;
        let left = count - values.len();
        if header & 1 == 0 {
            let run = header >> 1;
            ensure!(run > 0, "an empty run");
            let mut value = [0; 4];
            let stored = input.slice(usize::from(width).div_ceil(8))?;
            value[..stored.len()].copy_from_slice(stored);
            values.resize(values.len() + run.min(left), u32::from_le_bytes(value));
        } else {
            // Values come in groups of eight, so a group fills `width` whole bytes.
            let groups = header >> 1;
            ensure!(groups > 0, "an empty run");
            let size = groups
                .checked_mul(usize::from(width))
                .context("a run too long")?;
            let packed = input.slice(size)?;
            let mask = (1_u64 << width) - 1;
            let (mut buffer, mut bits, mut next) = (0_u64, 0, packed.iter());
            for _ in 0..groups.saturating_mul(8).min(left) {
                while bits < width {
                    let byte = next.next().context("a run cut short")?;
                    buffer |= u64::from(*byte) << bits;
                    bits += 8;
                }
                values.push((buffer & mask) as u32);
                buffer >>= width;
                bits -= width;
            }
        }
    }
    Ok(values)
}

/// Decompresses one Snappy block.
fn unsnap(block: &[u8]) -> Result<Vec<u8>> {
    let mut input = Input::new(block);
    let size = usize::try_from(varint(&mut input)?)?;
    // A block's densest element turns 3 bytes into 64, so `size` can't justify more than this.
    ensure!(size / 32 <= block.len(), "a block too short for its size");
    let mut output = Vec::with_capacity(size);
    while !input.is_empty() {
        let tag = input.byte()?;
        let high = usize::from(tag >> 2);
        let (length, offset) = match tag & 3 {
            0 => {
                let length = match high {
                    0..60 => high,
                    _ => input.little(high - 59)?,
                } + 1;
                output.extend_from_slice(input.slice(length)?);
                continue;
            }
            1 => (
                (high & 7) + 4,
                usize::from(tag >> 5) << 8 | usize::from(input.byte()?),
            ),
            2 => (high + 1, input.little(2)?),
            _ => (high + 1, input.little(4)?),
        };
        ensure!(
            (1..=output.len()).contains(&offset),
            "a copy from before the start"
        );
        let start = output.len() - offset;
        if offset >= length {
            output.extend_from_within(start..start + length);
        } else {
            // The copy overlaps what it writes, which repeats the last `offset` bytes.
            for at in start..start + length {
                output.push(output[at]);
            }
        }
    }
    ensure!(output.len() == size, "a block of the wrong size");
    Ok(output)
}

/// Bytes in memory, read from the front.
struct Input<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Input<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    fn is_empty(&self) -> bool {
        self.at == self.bytes.len()
    }

    fn slice(&mut self, length: usize) -> Result<&'a [u8]> {
        let rest = &self.bytes[self.at..];
        let taken = rest.get(..length).context("data cut short")?;
        self.at += length;
        Ok(taken)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.slice(1)?[0])
    }

    /// A little-endian integer of up to 4 bytes.
    fn little(&mut self, size: usize) -> Result<usize> {
        let bytes = self.slice(size)?;
        Ok(bytes
            .iter()
            .rev()
            .fold(0, |value, &byte| value << 8 | usize::from(byte)))
    }

    fn u32(&mut self) -> Result<usize> {
        self.little(4)
    }
}

impl Read for Input<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let read = (&self.bytes[self.at..]).read(buffer)?;
        self.at += read;
        Ok(read)
    }
}

fn byte(input: &mut dyn Read) -> Result<u8> {
    let mut byte = [0];
    input.read_exact(&mut byte)?;
    Ok(byte[0])
}

fn bytes(input: &mut dyn Read, length: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    input.take(length).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 == length, "data cut short");
    Ok(bytes)
}

fn varint(input: &mut dyn Read) -> Result<u64> {
    let mut value = 0;
    for shift in (0..64).step_by(7) {
        let byte = byte(input)?;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    bail!("an integer too long")
}

fn zigzag(input: &mut dyn Read) -> Result<i64> {
    let value = varint(input)?;
    Ok((value >> 1) as i64 ^ -((value & 1) as i64))
}

/// A value in Thrift's compact protocol, which Parquet's metadata and page headers use.
enum Thrift {
    Number(i64),
    Bytes(Vec<u8>),
    List(Vec<Thrift>),
    Structure(Vec<(i64, Thrift)>),
    /// A kind of value Parquet's readers can ignore.
    Other,
}

impl Thrift {
    fn structure(input: &mut dyn Read, depth: usize) -> Result<Self> {
        ensure!(depth < MAX_DEPTH, "metadata nested too deeply");
        let (mut fields, mut id) = (Vec::new(), 0_i64);
        loop {
            let header = byte(input)?;
            if header == 0 {
                return Ok(Self::Structure(fields));
            }
            id = match header >> 4 {
                0 => zigzag(input)?,
                step => id.checked_add(step.into()).context("a bad field ID")?,
            };
            let value = match header & 15 {
                1 => Self::Number(1),
                2 => Self::Number(0),
                kind => Self::value(input, kind, depth)?,
            };
            fields.push((id, value));
        }
    }

    fn value(input: &mut dyn Read, kind: u8, depth: usize) -> Result<Self> {
        Ok(match kind {
            1..=3 => Self::Number(byte(input)?.into()),
            4..=6 => Self::Number(zigzag(input)?),
            7 => {
                bytes(input, 8)?;
                Self::Other
            }
            8 => {
                let length = varint(input)?;
                Self::Bytes(bytes(input, length)?)
            }
            9 | 10 => {
                let header = byte(input)?;
                let count = match header >> 4 {
                    15 => varint(input)?,
                    count => count.into(),
                };
                Self::List(
                    (0..count)
                        .map(|_| Self::value(input, header & 15, depth + 1))
                        .collect::<Result<_>>()?,
                )
            }
            12 => Self::structure(input, depth + 1)?,
            _ => bail!("unsupported metadata type {kind}"),
        })
    }

    fn field(&self, id: i64) -> Result<&Self> {
        let Self::Structure(fields) = self else {
            bail!("metadata of the wrong type");
        };
        fields
            .iter()
            .find_map(|(field, value)| (*field == id).then_some(value))
            .with_context(|| format!("missing metadata field {id}"))
    }

    fn number(&self) -> Result<i64> {
        match self {
            Self::Number(number) => Ok(*number),
            _ => bail!("metadata of the wrong type"),
        }
    }

    fn text(&self) -> Result<&str> {
        match self {
            Self::Bytes(bytes) => Ok(std::str::from_utf8(bytes)?),
            _ => bail!("metadata of the wrong type"),
        }
    }

    fn list(&self) -> Result<&[Self]> {
        match self {
            Self::List(values) => Ok(values),
            _ => bail!("metadata of the wrong type"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_varint(mut value: u64, output: &mut Vec<u8>) {
        while value >= 0x80 {
            output.push(value as u8 | 0x80);
            value >>= 7;
        }
        output.push(value as u8);
    }

    fn write_structure(value: &Thrift, output: &mut Vec<u8>) {
        let Thrift::Structure(fields) = value else {
            panic!("not a structure")
        };
        let mut last = 0;
        for (id, value) in fields {
            output.push(((id - last) as u8) << 4 | kind(value));
            write_value(value, output);
            last = *id;
        }
        output.push(0);
    }

    fn kind(value: &Thrift) -> u8 {
        match value {
            Thrift::Number(_) => 6,
            Thrift::Bytes(_) => 8,
            Thrift::List(_) => 9,
            Thrift::Structure(_) => 12,
            Thrift::Other => panic!("not written"),
        }
    }

    fn write_value(value: &Thrift, output: &mut Vec<u8>) {
        match value {
            Thrift::Number(number) => {
                write_varint((number << 1 ^ number >> 63) as u64, output);
            }
            Thrift::Bytes(bytes) => {
                write_varint(bytes.len() as u64, output);
                output.extend(bytes);
            }
            Thrift::List(values) => {
                output.push((values.len() as u8) << 4 | kind(&values[0]));
                for value in values {
                    write_value(value, output);
                }
            }
            Thrift::Structure(_) => write_structure(value, output),
            Thrift::Other => panic!("not written"),
        }
    }

    fn number(value: i64) -> Thrift {
        Thrift::Number(value)
    }

    fn structure(fields: Vec<(i64, Thrift)>) -> Thrift {
        Thrift::Structure(fields)
    }

    /// A page of `count` values, compressed as one Snappy literal.
    fn page(kind: i64, encoding: i64, count: i64, data: &[u8]) -> Vec<u8> {
        assert!(data.len() <= 60);
        let mut stored = vec![data.len() as u8, (data.len() as u8 - 1) << 2];
        stored.extend(data);
        let (field, details) = match kind {
            0 => (
                5,
                vec![(1, number(count)), (2, number(encoding)), (3, number(RLE))],
            ),
            _ => (7, vec![(1, number(count)), (2, number(encoding))]),
        };
        let mut output = Vec::new();
        write_structure(
            &structure(vec![
                (1, number(kind)),
                (2, number(data.len() as i64)),
                (3, number(stored.len() as i64)),
                (field, structure(details)),
            ]),
            &mut output,
        );
        output.extend(stored);
        output
    }

    fn strings(values: &[&str]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| {
                let mut bytes = (value.len() as u32).to_le_bytes().to_vec();
                bytes.extend(value.as_bytes());
                bytes
            })
            .collect()
    }

    /// Five rows of an optional string column, a dictionary page then a plain one, and a
    /// required integer column.
    fn sample() -> Vec<u8> {
        let mut file = MAGIC.to_vec();
        let names = file.len();
        file.extend(page(2, PLAIN_DICTIONARY, 2, &strings(&["red", "bleu é"])));
        // Three values: levels 1, 0, 1 packed in one group, then indexes 1 and 0.
        file.extend(page(
            0,
            PLAIN_DICTIONARY,
            3,
            &[2, 0, 0, 0, 3, 0b101, 1, 3, 0b01],
        ));
        // Two values, both present: a run of two ones.
        let mut plain = vec![2, 0, 0, 0, 4, 1];
        plain.extend(strings(&["", "green"]));
        file.extend(page(0, PLAIN, 2, &plain));
        let counts = file.len();
        let numbers: Vec<u8> = [1_i64, -2, 3, i64::MAX, i64::MIN]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        file.extend(page(0, PLAIN, 5, &numbers));

        let leaf = |name: &str, repetition| {
            structure(vec![
                (3, number(repetition)),
                (4, Thrift::Bytes(name.into())),
            ])
        };
        let chunk = |kind, offset: usize| {
            structure(vec![(
                3,
                structure(vec![
                    (1, number(kind)),
                    (4, number(1)),
                    (5, number(5)),
                    (9, number(offset as i64)),
                ]),
            )])
        };
        let metadata = structure(vec![
            (
                2,
                Thrift::List(vec![
                    structure(vec![(4, Thrift::Bytes("schema".into()))]),
                    leaf("name", 1),
                    leaf("count", 0),
                ]),
            ),
            (
                4,
                Thrift::List(vec![structure(vec![
                    (
                        1,
                        Thrift::List(vec![chunk(BYTE_ARRAY, names), chunk(INT64, counts)]),
                    ),
                    (3, number(5)),
                ])]),
            ),
        ]);
        let start = file.len();
        write_structure(&metadata, &mut file);
        let length = (file.len() - start) as u32;
        file.extend(length.to_le_bytes());
        file.extend(MAGIC);
        file
    }

    type Cells = Vec<(Option<String>, Option<i64>)>;

    fn cells(file: &[u8], columns: &[&str]) -> Result<Cells> {
        let folder = tempfile::tempdir()?;
        let path = folder.path().join("sample.parquet");
        std::fs::write(&path, file)?;
        let mut cells = Vec::new();
        rows(&path, columns, &mut |row| {
            cells.push((row.string(0)?.map(str::to_owned), row.number(1)?));
            Ok(())
        })?;
        Ok(cells)
    }

    #[test]
    fn rows_hold_dictionary_plain_and_null_values() {
        let expected = [
            (Some("bleu é"), 1),
            (None, -2),
            (Some("red"), 3),
            (Some(""), i64::MAX),
            (Some("green"), i64::MIN),
        ]
        .map(|(name, count)| (name.map(str::to_owned), Some(count)));
        assert_eq!(cells(&sample(), &["name", "count"]).unwrap(), expected);
    }

    #[test]
    fn other_columns_and_damaged_files_are_errors() {
        let file = sample();
        let error = cells(&file, &["count", "name"]).unwrap_err();
        assert!(format!("{error:#}").contains("unexpected columns"));
        for length in 0..file.len() {
            assert!(cells(&file[..length], &["name", "count"]).is_err());
        }
        // A changed byte may still read as other values, but must not panic.
        for at in 0..file.len() {
            for flip in [1, 0x80, 0xff] {
                let mut damaged = file.clone();
                damaged[at] ^= flip;
                let _ = cells(&damaged, &["name", "count"]);
            }
        }
    }

    #[test]
    fn integers_unpack_across_bytes() {
        // 0 to 7 in 3 bits each, the example in the format's documentation, then a run.
        let packed = [3, 0b1000_1000, 0b1100_0110, 0b1111_1010, 6, 5];
        let values = hybrid(&mut Input::new(&packed), 3, 11).unwrap();
        assert_eq!(values, [0, 1, 2, 3, 4, 5, 6, 7, 5, 5, 5]);
    }

    #[test]
    fn snappy_copies_repeat_earlier_bytes() {
        // "ab", then 6 bytes from 2 back with each size of offset, the first overlapping.
        let block = [
            20,
            1 << 2,
            b'a',
            b'b',
            2 << 2 | 1,
            2,
            5 << 2 | 2,
            2,
            0,
            5 << 2 | 3,
            2,
            0,
            0,
            0,
        ];
        assert_eq!(unsnap(&block).unwrap(), b"ab".repeat(10));
        // A literal whose length takes a byte of its own.
        let mut long = vec![100, 60 << 2, 99];
        long.extend([7; 100]);
        assert_eq!(unsnap(&long).unwrap(), [7; 100]);
        assert!(unsnap(&[4, 1, 1]).is_err(), "copy before the start");
        assert!(unsnap(&[9, 0, b'a']).is_err(), "wrong size");
    }
}
