//! Lazy loaders for torchvision's optical-flow datasets.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use image::DynamicImage;
use rth::{Result, Tensor};

use super::data::{Dataset, invalid_index};
use super::geometry_files::{
    check_spatial, decode_rgb, directories, file_name, files, format_error, pfm, require_samples,
    required_file,
};

/// Training and evaluation splits used by flow and stereo datasets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Test,
}

/// Render passes for synthetic optical flow and stereo datasets.
#[derive(Debug, Clone, Copy)]
pub enum RenderPass {
    Clean,
    Final,
    Both,
}

impl RenderPass {
    pub(super) fn names(self) -> &'static [&'static str] {
        match self {
            Self::Clean => &["clean"],
            Self::Final => &["final"],
            Self::Both => &["clean", "final"],
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Camera {
    Left,
    Right,
    Both,
}

impl Camera {
    fn names(self) -> &'static [&'static str] {
        match self {
            Self::Left => &["left"],
            Self::Right => &["right"],
            Self::Both => &["left", "right"],
        }
    }
}

#[derive(Debug)]
pub struct FlowSample {
    pub first: Tensor,
    pub second: Tensor,
    /// Pixel displacement in `[2, H, W]` order.
    pub flow: Option<Tensor>,
    /// Boolean `[H, W]` mask for datasets with sparse targets.
    pub valid: Option<Tensor>,
}

#[derive(Debug, Clone, Copy)]
enum Encoding {
    Flo,
    Pfm,
    KittiPng,
}

#[derive(Debug)]
struct Record {
    first: PathBuf,
    second: PathBuf,
    target: Option<PathBuf>,
}

/// Indexes image and target paths at construction and decodes them in `get`.
#[derive(Debug)]
pub struct FlowDataset {
    records: Vec<Record>,
    encoding: Encoding,
}

impl FlowDataset {
    fn new(records: Vec<Record>, encoding: Encoding, name: &str) -> Result<Self> {
        Ok(Self { records: require_samples(records, name)?, encoding })
    }

    /// Flying Chairs split 1 is training and split 2 is validation.
    pub fn flying_chairs(root: impl AsRef<Path>, validation: bool) -> Result<Self> {
        let root = root.as_ref().join("FlyingChairs");
        let data = root.join("data");
        let flows = files(&data, "flo")?;
        let assignments = fs::read_to_string(root.join("FlyingChairs_train_val.txt"))?;
        let assignments: Vec<_> = assignments
            .split_whitespace()
            .map(str::parse::<u8>)
            .collect::<std::result::Result<_, _>>()?;
        if flows.len() != assignments.len() || assignments.iter().any(|id| !matches!(id, 1 | 2)) {
            return Err(format_error("Flying Chairs flow and split records do not match"));
        }
        let mut records = Vec::new();
        for (flow, id) in flows.into_iter().zip(assignments) {
            if id != if validation { 2 } else { 1 } {
                continue;
            }
            let prefix = flow
                .file_stem()
                .and_then(|name| name.to_str())
                .and_then(|s| s.strip_suffix("_flow"))
                .ok_or_else(|| format_error("invalid Flying Chairs flow filename"))?;
            let first = required_file(data.join(format!("{prefix}_img1.ppm")))?;
            let second = required_file(data.join(format!("{prefix}_img2.ppm")))?;
            records.push(Record { first, second, target: Some(flow) });
        }
        Self::new(records, Encoding::Flo, "FlyingChairs")
    }

    pub fn sintel(root: impl AsRef<Path>, split: Split, pass: RenderPass) -> Result<Self> {
        let root = root.as_ref().join("Sintel");
        let partition = if split == Split::Train { "training" } else { "test" };
        let mut records = Vec::new();
        for pass in pass.names() {
            for scene in directories(&root.join(partition).join(pass))? {
                let images = files(&scene, "png")?;
                for pair in images.windows(2) {
                    let target = if split == Split::Train {
                        Some(required_file(
                            root.join("training/flow")
                                .join(file_name(&scene)?)
                                .join(file_name(&pair[0])?)
                                .with_extension("flo"),
                        )?)
                    } else {
                        None
                    };
                    records.push(Record {
                        first: pair[0].clone(),
                        second: pair[1].clone(),
                        target,
                    });
                }
            }
        }
        Self::new(records, Encoding::Flo, "Sintel")
    }

    pub fn kitti(root: impl AsRef<Path>, split: Split) -> Result<Self> {
        let root = root.as_ref().join("KittiFlow").join(if split == Split::Train {
            "training"
        } else {
            "testing"
        });
        let annotation = (split == Split::Train).then(|| root.join("flow_occ"));
        Self::new(
            kitti_pairs(&root.join("image_2"), annotation.as_deref(), "_10.png")?,
            Encoding::KittiPng,
            "KittiFlow",
        )
    }

    pub fn flying_things_3d(
        root: impl AsRef<Path>,
        split: Split,
        pass: RenderPass,
        camera: Camera,
    ) -> Result<Self> {
        let root = root.as_ref().join("FlyingThings3D");
        let split = if split == Split::Train { "TRAIN" } else { "TEST" };
        let mut records = Vec::new();
        for pass in pass.names() {
            let images_root = root.join(format!("frames_{pass}pass")).join(split);
            for group in directories(&images_root)? {
                for scene in directories(&group)? {
                    let targets = root
                        .join("optical_flow")
                        .join(split)
                        .join(file_name(&group)?)
                        .join(file_name(&scene)?);
                    for camera in camera.names() {
                        let images = files(&scene.join(camera), "png")?;
                        for (direction, backwards) in [("into_future", false), ("into_past", true)]
                        {
                            let flows = files(&targets.join(direction).join(camera), "pfm")?;
                            if images.len() < flows.len() {
                                return Err(format_error(
                                    "FlyingThings3D has more flow files than image frames",
                                ));
                            }
                            for (i, pair) in
                                images.windows(2).take(flows.len().saturating_sub(1)).enumerate()
                            {
                                let (first, second) = if backwards { (1, 0) } else { (0, 1) };
                                records.push(Record {
                                    first: pair[first].clone(),
                                    second: pair[second].clone(),
                                    target: Some(flows[i + first].clone()),
                                });
                            }
                        }
                    }
                }
            }
        }
        Self::new(records, Encoding::Pfm, "FlyingThings3D")
    }

    pub fn hd1k(root: impl AsRef<Path>, split: Split) -> Result<Self> {
        let root = root.as_ref().join("hd1k");
        let mut records = Vec::new();
        if split == Split::Test {
            records = kitti_pairs(&root.join("hd1k_challenge/image_2"), None, "10.png")?;
        } else {
            let images = group_sequence(files(&root.join("hd1k_input/image_2"), "png")?)?;
            for (sequence, flow) in
                group_sequence(files(&root.join("hd1k_flow_gt/flow_occ"), "png")?)?
            {
                let frames = images
                    .get(&sequence)
                    .ok_or_else(|| format_error("HD1K flow has no image sequence"))?;
                if frames.len() < flow.len() {
                    return Err(format_error("HD1K has more flow files than image frames"));
                }
                for i in 0..flow.len().saturating_sub(1) {
                    if frames[i].file_name() != flow[i].file_name() {
                        return Err(format_error("HD1K flow filename does not match the image"));
                    }
                    records.push(Record {
                        first: frames[i].clone(),
                        second: frames[i + 1].clone(),
                        target: Some(flow[i].clone()),
                    });
                }
            }
        }
        Self::new(records, Encoding::KittiPng, "HD1K")
    }
}

impl Dataset for FlowDataset {
    type Sample = FlowSample;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Result<FlowSample> {
        let record = self.records.get(index).ok_or_else(|| invalid_index(index))?;
        let first = decode_rgb(&record.first)?;
        let second = decode_rgb(&record.second)?;
        check_spatial(&second, &first)?;
        let (flow, valid) = match (&record.target, self.encoding) {
            (None, _) => (None, None),
            (Some(path), Encoding::Flo) => (Some(read_flo(path)?), None),
            (Some(path), Encoding::Pfm) => (Some(pfm(path, 2)?), None),
            (Some(path), Encoding::KittiPng) => {
                let (flow, valid) = read_kitti(path)?;
                (Some(flow), Some(valid))
            }
        };
        if let Some(flow) = &flow {
            check_spatial(flow, &first)?;
        }
        Ok(FlowSample { first, second, flow, valid })
    }
}

fn kitti_pairs(dir: &Path, annotation: Option<&Path>, suffix: &str) -> Result<Vec<Record>> {
    let mut records = Vec::new();
    for first in files(dir, "png")? {
        let Some(name) = first.file_name().and_then(|x| x.to_str()) else { continue };
        if !name.ends_with(suffix) {
            continue;
        }
        let prefix = name
            .strip_suffix("10.png")
            .ok_or_else(|| format_error(format!("invalid KITTI frame filename: {name}")))?;
        let second = required_file(dir.join(format!("{prefix}11.png")))?;
        let target = annotation.map(|root| required_file(root.join(name))).transpose()?;
        records.push(Record { first, second, target });
    }
    Ok(records)
}

fn group_sequence(paths: Vec<PathBuf>) -> Result<BTreeMap<String, Vec<PathBuf>>> {
    let mut result = BTreeMap::<String, Vec<_>>::new();
    for path in paths {
        let key = path
            .file_name()
            .and_then(|x| x.to_str())
            .and_then(|s| s.split_once('_'))
            .ok_or_else(|| format_error("invalid HD1K sequence filename"))?
            .0;
        result.entry(key.to_owned()).or_default().push(path);
    }
    Ok(result)
}

fn read_flo(path: &Path) -> Result<Tensor> {
    let bytes = fs::read(path)?;
    let [b'P', b'I', b'E', b'H', w0, w1, w2, w3, h0, h1, h2, h3, payload @ ..] = bytes.as_slice()
    else {
        return Err(format_error("invalid Middlebury .flo header")
            .path_context(&path.display().to_string()));
    };
    let w = i32::from_le_bytes([*w0, *w1, *w2, *w3]);
    let h = i32::from_le_bytes([*h0, *h1, *h2, *h3]);
    if w <= 0
        || h <= 0
        || (w as usize).checked_mul(h as usize).and_then(|n| n.checked_mul(8))
            != Some(payload.len())
    {
        return Err(format_error("Middlebury .flo dimensions do not match its payload"));
    }
    let values: Vec<_> =
        payload.as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect();
    Tensor::f_from_slice(&values)?.f_view([i64::from(h), i64::from(w), 2])?.f_permute([2, 0, 1])
}

fn read_kitti(path: &Path) -> Result<(Tensor, Tensor)> {
    let DynamicImage::ImageRgb16(img) = crate::io::image::decode(path)? else {
        return Err(format_error("KITTI flow requires a 16-bit RGB PNG"));
    };
    let (h, w) = (i64::from(img.height()), i64::from(img.width()));
    let mut flow = Vec::with_capacity(img.as_raw().len() / 3 * 2);
    let mut valid = Vec::with_capacity(img.as_raw().len() / 3);
    for pixel in img.as_raw().chunks_exact(3) {
        flow.extend(pixel[..2].iter().map(|&v| (f32::from(v) - 32768.0) / 64.0));
        valid.push(pixel[2] != 0);
    }
    Ok((
        Tensor::f_from_slice(&flow)?.f_view([h, w, 2])?.f_permute([2, 0, 1])?,
        Tensor::f_from_slice(&valid)?.f_view([h, w])?,
    ))
}
