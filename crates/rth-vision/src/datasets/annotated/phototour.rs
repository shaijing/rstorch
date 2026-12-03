use std::fs;
use std::path::{Path, PathBuf};

use rth::{Result, Tensor};

use super::{checked_path, entries, fields, has_extension, invalid, invalid_index, number};
use crate::datasets::data::Dataset;
use crate::io::image;

const PATCH: u32 = 64;

#[derive(Debug)]
pub enum PhotoTourSample {
    Patch(Tensor),
    Pair { first: Tensor, second: Tensor, matches: bool },
}

struct Sheet {
    path: PathBuf,
    first_index: usize,
    columns: u32,
}

/// PhotoTour patches from local raw bitmap sheets.
pub struct PhotoTour {
    sheets: Vec<Sheet>,
    labels: Vec<u32>,
    pairs: Option<Vec<(usize, usize, bool)>>,
}

impl PhotoTour {
    /// Opens `root/name`. Training reads individual patches and evaluation
    /// reads annotated pairs. Each patch is a HW byte tensor.
    pub fn new(root: impl AsRef<Path>, name: &str, train: bool) -> Result<Self> {
        let folder = checked_path(root.as_ref(), name)?;
        let labels = fs::read_to_string(folder.join("info.txt"))?
            .lines()
            .map(|line| {
                let id = line
                    .split_ascii_whitespace()
                    .next()
                    .ok_or_else(|| invalid("missing PhotoTour point ID"))?;
                number(id, "PhotoTour point ID")
            })
            .collect::<Result<Vec<_>>>()?;
        let mut sheets = Vec::new();
        let mut available = 0usize;
        for path in entries(&folder)?.into_iter().filter(|path| has_extension(path, "bmp")) {
            let (w, h) = ::image::image_dimensions(&path).map_err(|error| {
                invalid(format!("invalid PhotoTour bitmap {}: {error}", path.display()))
            })?;
            if w == 0 || h == 0 || w % PATCH != 0 || h % PATCH != 0 {
                return Err(invalid(format!("invalid PhotoTour bitmap dimensions {w}x{h}")));
            }
            let columns = w / PATCH;
            sheets.push(Sheet { path, first_index: available, columns });
            available += columns as usize * (h / PATCH) as usize;
        }
        if labels.len() > available || labels.is_empty() {
            return Err(invalid("PhotoTour label count does not match available patches"));
        }
        let pairs = if train {
            None
        } else {
            let data = fs::read_to_string(folder.join("m50_100000_100000_0.txt"))?;
            Some(
                data.lines()
                    .filter(|line| !line.trim().is_empty())
                    .map(|line| {
                        let [first, point1, _, second, point2, _] = fields(line, "PhotoTour pair")?;
                        let first = number::<usize>(first, "PhotoTour patch index")?;
                        let second = number::<usize>(second, "PhotoTour patch index")?;
                        if first >= labels.len() || second >= labels.len() {
                            return Err(invalid("PhotoTour pair references an unknown patch"));
                        }
                        Ok((first, second, point1 == point2))
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        };
        Ok(Self { sheets, labels, pairs })
    }

    pub fn labels(&self) -> &[u32] {
        &self.labels
    }

    fn patch(&self, index: usize) -> Result<Tensor> {
        if index >= self.labels.len() {
            return Err(invalid_index(index));
        }
        let sheet =
            &self.sheets[self.sheets.partition_point(|sheet| sheet.first_index <= index) - 1];
        let offset = (index - sheet.first_index) as u32;
        let x = (offset % sheet.columns) * PATCH;
        let y = (offset / sheet.columns) * PATCH;
        let bitmap = image::decode(&sheet.path)?.into_luma8();
        if x.saturating_add(PATCH) > bitmap.width() || y.saturating_add(PATCH) > bitmap.height() {
            return Err(invalid("PhotoTour bitmap dimensions changed after indexing"));
        }
        let data = ::image::imageops::crop_imm(&bitmap, x, y, PATCH, PATCH).to_image().into_raw();
        Tensor::f_from_slice(&data)?.f_reshape([PATCH as i64, PATCH as i64])
    }
}

impl Dataset for PhotoTour {
    type Sample = PhotoTourSample;

    fn len(&self) -> usize {
        self.pairs.as_ref().map_or(self.labels.len(), Vec::len)
    }

    fn get(&self, index: usize) -> Result<PhotoTourSample> {
        if let Some(pairs) = &self.pairs {
            let &(first, second, matches) =
                pairs.as_slice().get(index).ok_or_else(|| invalid_index(index))?;
            Ok(PhotoTourSample::Pair {
                first: self.patch(first)?,
                second: self.patch(second)?,
                matches,
            })
        } else {
            Ok(PhotoTourSample::Patch(self.patch(index)?))
        }
    }
}
