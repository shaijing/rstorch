//! MATLAB level-5 reader for dataset metadata and image arrays.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Read};
use std::path::Path;

use flate2::read::ZlibDecoder;
use rth::{Result, RthError};

fn invalid(message: &str) -> RthError {
    io::Error::new(io::ErrorKind::InvalidData, message).into()
}

#[derive(Clone, Copy)]
enum Endian {
    Little,
    Big,
}

impl Endian {
    fn u16(self, bytes: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(bytes),
            Self::Big => u16::from_be_bytes(bytes),
        }
    }

    fn u32(self, bytes: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(bytes),
            Self::Big => u32::from_be_bytes(bytes),
        }
    }

    fn u64(self, bytes: [u8; 8]) -> u64 {
        match self {
            Self::Little => u64::from_le_bytes(bytes),
            Self::Big => u64::from_be_bytes(bytes),
        }
    }
}

const MATRIX: u32 = 14;
const COMPRESSED: u32 = 15;

struct Element<'a> {
    kind: u32,
    content: &'a [u8],
}

struct Elements<'a> {
    data: &'a [u8],
    endian: Endian,
}

impl<'a> Elements<'a> {
    fn element(&mut self) -> Result<Element<'a>> {
        let header =
            self.data.get(..8).ok_or_else(|| invalid("truncated MATLAB element header"))?;
        let kind = self.endian.u32(header[..4].try_into().unwrap());
        if kind > u16::MAX as u32 {
            let kind = self.endian.u16(header[..2].try_into().unwrap()).into();
            let size = usize::from(self.endian.u16(header[2..4].try_into().unwrap()));
            if !(1..=4).contains(&size) {
                return Err(invalid("invalid MATLAB packed element length"));
            }
            self.data = &self.data[8..];
            return Ok(Element { kind, content: &header[4..4 + size] });
        }
        let size = self.endian.u32(header[4..8].try_into().unwrap()) as usize;
        let remaining = &self.data[8..];
        let content =
            remaining.get(..size).ok_or_else(|| invalid("truncated MATLAB data element"))?;
        let stride = if kind == COMPRESSED {
            size
        } else {
            size.checked_add(7).ok_or_else(|| invalid("MATLAB element length overflow"))? & !7
        };
        self.data =
            remaining.get(stride..).ok_or_else(|| invalid("truncated MATLAB element padding"))?;
        Ok(Element { kind, content })
    }
}

pub(super) struct MatArray {
    pub dims: Vec<usize>,
    data: ArrayData,
}

enum ArrayData {
    Numeric { kind: u32, bytes: Vec<u8>, endian: Endian },
    Cells(Vec<MatArray>),
    Structs(Vec<BTreeMap<String, MatArray>>),
    Sparse { rows: Vec<usize>, columns: Vec<usize>, values: Vec<f64> },
    Unsupported,
}

impl MatArray {
    pub fn bytes(&self) -> Result<&[u8]> {
        match &self.data {
            ArrayData::Numeric { kind: 2, bytes, .. } => Ok(bytes),
            _ => Err(invalid("MATLAB array is not uint8")),
        }
    }

    pub fn integers(&self) -> Result<Vec<i64>> {
        let ArrayData::Numeric { kind, bytes, endian } = &self.data else {
            return Err(invalid("expected a numeric MATLAB array"));
        };
        let width = scalar_width(*kind).ok_or_else(|| invalid("unsupported MATLAB scalar type"))?;
        bytes
            .chunks_exact(width)
            .map(|value| {
                let integer = match kind {
                    1 => i64::from(value[0] as i8),
                    2 | 16 => i64::from(value[0]),
                    3 => i64::from(endian.u16(value.try_into().unwrap()) as i16),
                    4 | 17 => i64::from(endian.u16(value.try_into().unwrap())),
                    5 => i64::from(endian.u32(value.try_into().unwrap()) as i32),
                    6 | 18 => i64::from(endian.u32(value.try_into().unwrap())),
                    7 => {
                        float_integer(f32::from_bits(endian.u32(value.try_into().unwrap())).into())?
                    }
                    9 => float_integer(f64::from_bits(endian.u64(value.try_into().unwrap())))?,
                    12 => endian.u64(value.try_into().unwrap()) as i64,
                    13 => i64::try_from(endian.u64(value.try_into().unwrap()))
                        .map_err(|_| invalid("MATLAB unsigned integer outside i64 range"))?,
                    _ => unreachable!(),
                };
                Ok(integer)
            })
            .collect()
    }

    pub fn floats(&self) -> Result<Vec<f64>> {
        match &self.data {
            ArrayData::Numeric { kind: 9, bytes, endian } => Ok(bytes
                .chunks_exact(8)
                .map(|v| f64::from_bits(endian.u64(v.try_into().unwrap())))
                .collect()),
            ArrayData::Numeric { kind: 7, bytes, endian } => Ok(bytes
                .chunks_exact(4)
                .map(|v| f64::from(f32::from_bits(endian.u32(v.try_into().unwrap()))))
                .collect()),
            _ => Ok(self.integers()?.into_iter().map(|n| n as f64).collect()),
        }
    }

    pub fn string(&self) -> Result<String> {
        match &self.data {
            ArrayData::Numeric { kind: 1 | 2 | 16, bytes, .. } => {
                String::from_utf8(bytes.clone()).map_err(|_| invalid("invalid UTF-8 MATLAB string"))
            }
            ArrayData::Numeric { kind: 3 | 4 | 17, bytes, endian } => String::from_utf16(
                &bytes
                    .chunks_exact(2)
                    .map(|v| endian.u16(v.try_into().unwrap()))
                    .collect::<Vec<_>>(),
            )
            .map_err(|_| invalid("invalid UTF-16 MATLAB string")),
            ArrayData::Numeric { kind: 18, bytes, endian } => bytes
                .chunks_exact(4)
                .map(|v| {
                    char::from_u32(endian.u32(v.try_into().unwrap()))
                        .ok_or_else(|| invalid("invalid UTF-32 MATLAB string"))
                })
                .collect(),
            _ => Err(invalid("expected a MATLAB string")),
        }
    }

    pub fn cells(&self) -> Result<&[MatArray]> {
        match &self.data {
            ArrayData::Cells(values) => Ok(values),
            _ => Err(invalid("expected a MATLAB cell array")),
        }
    }

    /// Returns the row indices, column pointers, and values of a real
    /// compressed-column sparse matrix.
    pub fn sparse(&self) -> Result<(&[usize], &[usize], &[f64])> {
        match &self.data {
            ArrayData::Sparse { rows, columns, values } => Ok((rows, columns, values)),
            _ => Err(invalid("expected a MATLAB sparse matrix")),
        }
    }

    pub fn structs(&self) -> Result<&[BTreeMap<String, MatArray>]> {
        match &self.data {
            ArrayData::Structs(values) => Ok(values),
            _ => Err(invalid("expected a MATLAB struct array")),
        }
    }
}

fn float_integer(value: f64) -> Result<i64> {
    if value.is_finite()
        && value.fract() == 0.0
        && value >= i64::MIN as f64
        && value < -(i64::MIN as f64)
    {
        Ok(value as i64)
    } else {
        Err(invalid("MATLAB float is not an i64"))
    }
}

fn scalar_width(kind: u32) -> Option<usize> {
    match kind {
        1 | 2 | 16 => Some(1),
        3 | 4 | 17 => Some(2),
        5 | 6 | 7 | 18 => Some(4),
        9 | 12 | 13 => Some(8),
        _ => None,
    }
}

fn name(bytes: &[u8]) -> Result<String> {
    let bytes = bytes.split(|byte| *byte == 0).next().unwrap_or_default();
    String::from_utf8(bytes.to_vec()).map_err(|_| invalid("invalid MATLAB variable name"))
}

fn matrix(bytes: &[u8], endian: Endian, depth: usize) -> Result<(String, MatArray)> {
    if depth >= 64 {
        return Err(invalid("MATLAB matrix nesting exceeds limit"));
    }
    let mut elements = Elements { data: bytes, endian };
    let flags = elements.element()?;
    if flags.kind != 6 || flags.content.len() != 8 {
        return Err(invalid("invalid MATLAB matrix flags"));
    }
    let flags = endian.u32(flags.content[..4].try_into().unwrap());
    let class = flags & 0xff;
    let dim = elements.element()?;
    if dim.kind != 5 || dim.content.len() % 4 != 0 {
        return Err(invalid("invalid MATLAB array dimensions"));
    }
    let dims = dim
        .content
        .chunks_exact(4)
        .map(|dim| {
            let dim = endian.u32(dim.try_into().unwrap()) as i32;
            usize::try_from(dim).map_err(|_| invalid("negative MATLAB dimension"))
        })
        .collect::<Result<Vec<_>>>()?;
    let entries = dims
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| invalid("MATLAB element count overflow"))?;
    let variable = name(elements.element()?.content)?;
    let nested = |elements: &mut Elements<'_>| {
        let entry = elements.element()?;
        if entry.kind != MATRIX {
            return Err(invalid("expected MATLAB nested matrix"));
        }
        matrix(entry.content, endian, depth + 1).map(|(_, array)| array)
    };
    let data = match class {
        1 => {
            if entries > elements.data.len() / 8 {
                return Err(invalid("truncated MATLAB cell array"));
            }
            ArrayData::Cells((0..entries).map(|_| nested(&mut elements)).collect::<Result<_>>()?)
        }
        2 => {
            let width = elements.element()?;
            if width.kind != 5 || width.content.len() != 4 {
                return Err(invalid("invalid MATLAB struct field length"));
            }
            let width = endian.u32(width.content.try_into().unwrap()) as usize;
            let fields = elements.element()?.content;
            if width == 0 || fields.len() % width != 0 {
                return Err(invalid("invalid MATLAB struct field table"));
            }
            let fields = fields.chunks_exact(width).map(name).collect::<Result<Vec<_>>>()?;
            if entries.checked_mul(fields.len()).is_none_or(|count| count > elements.data.len() / 8)
            {
                return Err(invalid("truncated MATLAB struct array"));
            }
            let mut structs = Vec::new();
            structs
                .try_reserve(entries)
                .map_err(|_| invalid("MATLAB struct array exceeds memory limits"))?;
            for _ in 0..entries {
                let fields = fields
                    .iter()
                    .map(|field| Ok((field.clone(), nested(&mut elements)?)))
                    .collect::<Result<BTreeMap<_, _>>>()?;
                structs.push(fields);
            }
            ArrayData::Structs(structs)
        }
        5 if flags & 0x0800 == 0 => {
            let [height, width] = dims.as_slice() else {
                return Err(invalid("sparse MATLAB matrix must have two dimensions"));
            };
            let indices = |element: Element<'_>| {
                if element.kind != 5 || element.content.len() % 4 != 0 {
                    return Err(invalid("invalid MATLAB sparse matrix indices"));
                }
                element
                    .content
                    .chunks_exact(4)
                    .map(|bytes| {
                        usize::try_from(endian.u32(bytes.try_into().unwrap()) as i32)
                            .map_err(|_| invalid("negative MATLAB sparse matrix index"))
                    })
                    .collect::<Result<Vec<_>>>()
            };
            let mut rows = indices(elements.element()?)?;
            let columns = indices(elements.element()?)?;
            let field = elements.element()?;
            let scalar_width = scalar_width(field.kind)
                .ok_or_else(|| invalid("unsupported MATLAB sparse data type"))?;
            if columns.len() != width + 1
                || columns.first() != Some(&0)
                || !columns.is_sorted()
                || field.content.len() % scalar_width != 0
            {
                return Err(invalid("invalid MATLAB sparse matrix column pointers"));
            }
            let used = *columns.last().unwrap();
            if used > rows.len()
                || used > field.content.len() / scalar_width
                || rows[..used].iter().any(|row| row >= height)
            {
                return Err(invalid("MATLAB sparse matrix index is outside its dimensions"));
            }
            rows.truncate(used);
            let values = MatArray {
                dims: vec![used],
                data: ArrayData::Numeric {
                    kind: field.kind,
                    bytes: field.content[..used * scalar_width].to_vec(),
                    endian,
                },
            }
            .floats()?;
            ArrayData::Sparse { rows, columns, values }
        }
        4 | 6..=15 if flags & 0x0800 == 0 => {
            let field = elements.element()?;
            let width = scalar_width(field.kind)
                .ok_or_else(|| invalid("unsupported MATLAB numeric data type"))?;
            if field.content.len() % width != 0
                || (class != 4 && field.content.len() / width != entries)
            {
                return Err(invalid("invalid MATLAB numeric array length"));
            }
            ArrayData::Numeric { kind: field.kind, bytes: field.content.to_vec(), endian }
        }
        _ => ArrayData::Unsupported,
    };
    Ok((variable, MatArray { dims, data }))
}

pub(super) fn read(path: &Path) -> Result<BTreeMap<String, MatArray>> {
    let bytes = fs::read(path)?;
    let endian = match bytes.get(126..128) {
        Some(b"IM") => Endian::Little,
        Some(b"MI") => Endian::Big,
        _ => return Err(invalid("expected a MATLAB level-5 file")),
    };
    let mut variables = BTreeMap::new();
    let mut elements = Elements { data: &bytes[128..], endian };
    while !elements.data.is_empty() {
        let item = elements.element()?;
        let (name, array) = match item.kind {
            MATRIX => matrix(item.content, endian, 0)?,
            COMPRESSED => {
                let mut decoded = Vec::new();
                ZlibDecoder::new(item.content).read_to_end(&mut decoded)?;
                let item = Elements { data: &decoded, endian }.element()?;
                if item.kind != MATRIX {
                    return Err(invalid("expected MATLAB matrix in compressed element"));
                }
                matrix(item.content, endian, 0)?
            }
            _ => continue,
        };
        variables.insert(name, array);
    }
    Ok(variables)
}

pub(super) fn field<'a>(
    values: &'a BTreeMap<String, MatArray>,
    field: &str,
) -> Result<&'a MatArray> {
    values.get(field).ok_or_else(|| invalid(&format!("missing MATLAB field {field:?}")))
}
