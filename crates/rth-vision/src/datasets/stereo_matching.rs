//! Lazy stereo image pairs and disparity datasets.

use std::fs::File;
use std::path::{Path, PathBuf};

use image::DynamicImage;
use rand::seq::IndexedRandom;
use rth::{Result, Tensor};

use super::data::{Dataset, invalid_index};
use super::geometry_files::{
    check_spatial, decode_rgb, directories, file_name, files, format_error, pfm, require_samples,
    required_file,
};
use super::optical_flow::{RenderPass, Split};

#[derive(Debug)]
pub struct StereoSample {
    pub left: Tensor,
    pub right: Tensor,
    pub left_target: Option<Disparity>,
    pub right_target: Option<Disparity>,
}

#[derive(Debug)]
pub struct Disparity {
    /// Disparity in pixels as `[1, H, W]`.
    pub values: Tensor,
    pub valid: Option<Tensor>,
}

#[derive(Debug, Clone, Copy)]
pub enum MiddleburySplit {
    Test,
    Train(Calibration),
    Additional(Calibration),
}

#[derive(Debug, Clone, Copy)]
pub enum Calibration {
    Perfect,
    Imperfect,
    Both,
}

#[derive(Debug, Clone, Copy)]
pub enum FallingThingsVariant {
    Single,
    Mixed,
    Both,
}

#[derive(Debug, Clone, Copy)]
pub enum SceneFlowVariant {
    FlyingThings3D,
    Driving,
    Monkaa,
}

#[derive(Debug, Clone, Copy)]
enum Encoding {
    Pfm,
    Middlebury,
    Eth3d,
    Png(f32),
    Sintel,
    FallingThings,
}

#[derive(Debug)]
struct Record {
    left: PathBuf,
    right: PathBuf,
    left_target: Option<PathBuf>,
    right_target: Option<PathBuf>,
}

#[derive(Debug)]
pub struct StereoDataset {
    records: Vec<Record>,
    encoding: Encoding,
    use_ambient_views: bool,
}

impl StereoDataset {
    fn new(records: Vec<Record>, encoding: Encoding, name: &str) -> Result<Self> {
        Ok(Self { records: require_samples(records, name)?, encoding, use_ambient_views: false })
    }

    pub fn carla(root: impl AsRef<Path>) -> Result<Self> {
        Self::new(
            scene_records(
                &root.as_ref().join("carla-highres/trainingF"),
                "im0.png",
                "im1.png",
                Some("disp0GT.pfm"),
                Some("disp1GT.pfm"),
                |_| true,
            )?,
            Encoding::Pfm,
            "CarlaStereo",
        )
    }

    pub fn kitti_2012(root: impl AsRef<Path>, split: Split) -> Result<Self> {
        let dir = root.as_ref().join("Kitti2012").join(kitti_split(split));
        let mut records = Vec::new();
        for left in files(&dir.join("colored_0"), "png")? {
            let name = file_name(&left)?;
            if !name.to_string_lossy().ends_with("_10.png") {
                continue;
            }
            let right = dir.join("colored_1").join(name);
            let target = (split == Split::Train).then(|| dir.join("disp_noc").join(name));
            records.push(record(left, right, target, None)?);
        }
        Self::new(records, Encoding::Png(256.0), "Kitti2012Stereo")
    }

    pub fn kitti_2015(root: impl AsRef<Path>, split: Split) -> Result<Self> {
        let dir = root.as_ref().join("Kitti2015").join(kitti_split(split));
        let mut records = Vec::new();
        for left in files(&dir.join("image_2"), "png")? {
            let name = file_name(&left)?;
            let right = dir.join("image_3").join(name);
            let targets = ["disp_occ_0", "disp_occ_1"]
                .map(|component| (split == Split::Train).then(|| dir.join(component).join(name)));
            let [left_target, right_target] = targets;
            records.push(record(left, right, left_target, right_target)?);
        }
        Self::new(records, Encoding::Png(256.0), "Kitti2015Stereo")
    }

    pub fn middlebury_2014(
        root: impl AsRef<Path>,
        split: MiddleburySplit,
        use_ambient_views: bool,
    ) -> Result<Self> {
        let (name, calibration) = match split {
            MiddleburySplit::Test => ("test", None),
            MiddleburySplit::Train(c) => ("train", Some(c)),
            MiddleburySplit::Additional(c) => ("additional", Some(c)),
        };
        let mut result = Self::new(
            scene_records(
                &root.as_ref().join("Middlebury2014").join(name),
                "im0.png",
                "im1.png",
                calibration.map(|_| "disp0.pfm"),
                calibration.map(|_| "disp1.pfm"),
                |path| {
                    let Some(name) = path.file_name() else { return false };
                    let name = name.to_string_lossy();
                    match calibration {
                        None => true,
                        Some(Calibration::Perfect) => name.ends_with("-perfect"),
                        Some(Calibration::Imperfect) => name.ends_with("-imperfect"),
                        Some(Calibration::Both) => {
                            name.ends_with("-perfect") || name.ends_with("-imperfect")
                        }
                    }
                },
            )?,
            Encoding::Middlebury,
            "Middlebury2014Stereo",
        )?;
        result.use_ambient_views = use_ambient_views;
        Ok(result)
    }

    pub fn cre_stereo(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().join("CREStereo");
        let mut records = Vec::new();
        for source in ["shapenet", "reflective", "tree", "hole"] {
            stereo_suffix_pairs(
                &mut records,
                &root.join(source),
                ["_left.jpg", "_right.jpg"],
                ["_left.disp.png", "_right.disp.png"],
            )?;
        }
        Self::new(records, Encoding::Png(32.0), "CREStereo")
    }

    pub fn falling_things(root: impl AsRef<Path>, variant: FallingThingsVariant) -> Result<Self> {
        let root = root.as_ref().join("FallingThings");
        let mut records = Vec::new();
        for (kind, depth) in [("single", 2), ("mixed", 1)] {
            if matches!(
                (variant, kind),
                (FallingThingsVariant::Single, "mixed") | (FallingThingsVariant::Mixed, "single")
            ) {
                continue;
            }
            for scene in at_depth(&root.join(kind), depth)? {
                stereo_suffix_pairs(
                    &mut records,
                    &scene,
                    [".left.jpg", ".right.jpg"],
                    [".left.depth.png", ".right.depth.png"],
                )?;
            }
        }
        Self::new(records, Encoding::FallingThings, "FallingThingsStereo")
    }

    pub fn scene_flow(
        root: impl AsRef<Path>,
        variant: SceneFlowVariant,
        pass: RenderPass,
    ) -> Result<Self> {
        let (name, depth) = match variant {
            SceneFlowVariant::FlyingThings3D => ("FlyingThings3D", 3),
            SceneFlowVariant::Driving => ("Driving", 3),
            SceneFlowVariant::Monkaa => ("Monkaa", 1),
        };
        let root = root.as_ref().join("SceneFlow").join(name);
        let mut records = Vec::new();
        for pass in pass.names() {
            let frames = root.join(format!("frames_{pass}pass"));
            for scene in at_depth(&frames, depth)? {
                let relative =
                    scene.strip_prefix(&frames).map_err(|error| rth::RthError::Context {
                        context: format!("{} is outside {}", scene.display(), frames.display()),
                        source: Box::new(error),
                    })?;
                let targets = root.join("disparity").join(relative);
                for left in files(&scene.join("left"), "png")? {
                    let name = file_name(&left)?;
                    let right = scene.join("right").join(name);
                    let left_target = targets.join("left").join(name).with_extension("pfm");
                    let right_target = targets.join("right").join(name).with_extension("pfm");
                    records.push(record(left, right, Some(left_target), Some(right_target))?);
                }
            }
        }
        Self::new(records, Encoding::Pfm, "SceneFlowStereo")
    }

    pub fn sintel(root: impl AsRef<Path>, pass: RenderPass) -> Result<Self> {
        let root = root.as_ref().join("Sintel/training");
        let mut records = Vec::new();
        let passes: &[&str] =
            if matches!(pass, RenderPass::Both) { &["final", "clean"] } else { pass.names() };
        for pass in passes {
            let left_root = root.join(format!("{pass}_left"));
            for scene in directories(&left_root)? {
                let name = file_name(&scene)?;
                let right_root = root.join(format!("{pass}_right")).join(name);
                let disparity = root.join("disparities").join(name);
                for left in files(&scene, "png")? {
                    let name = file_name(&left)?;
                    let right = right_root.join(name);
                    let target = disparity.join(name);
                    records.push(record(left, right, Some(target), None)?);
                }
            }
        }
        Self::new(records, Encoding::Sintel, "SintelStereo")
    }

    pub fn in_stereo_2k(root: impl AsRef<Path>, split: Split) -> Result<Self> {
        let partition = if split == Split::Train { "train" } else { "test" };
        Self::new(
            scene_records(
                &root.as_ref().join("InStereo2k").join(partition),
                "left.png",
                "right.png",
                Some("left_disp.png"),
                Some("right_disp.png"),
                |_| true,
            )?,
            Encoding::Png(1024.0),
            "InStereo2k",
        )
    }

    pub fn eth3d(root: impl AsRef<Path>, split: Split) -> Result<Self> {
        let root = root.as_ref().join("ETH3D");
        let partition = if split == Split::Train { "two_view_training" } else { "two_view_test" };
        let mut records = Vec::new();
        for scene in directories(&root.join(partition))? {
            let target = (split == Split::Train)
                .then(|| {
                    Ok::<_, rth::RthError>(
                        root.join("two_view_training_gt")
                            .join(file_name(&scene)?)
                            .join("disp0GT.pfm"),
                    )
                })
                .transpose()?;
            records.push(record(scene.join("im0.png"), scene.join("im1.png"), target, None)?);
        }
        Self::new(records, Encoding::Eth3d, "ETH3DStereo")
    }
}

impl Dataset for StereoDataset {
    type Sample = StereoSample;

    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let record = self.records.get(index).ok_or_else(|| invalid_index(index))?;
        let left = decode_rgb(&record.left)?;
        let alternate;
        let right = if self.use_ambient_views {
            alternate =
                ["im1.png", "im1E.png", "im1L.png"].map(|file| record.right.with_file_name(file));
            let choices: Vec<_> = alternate.iter().filter(|p| p.is_file()).collect();
            choices.choose(&mut rand::rng()).copied().unwrap_or(&record.right)
        } else {
            &record.right
        };
        let right = decode_rgb(right)?;
        check_spatial(&right, &left)?;
        let target = |path: &Option<PathBuf>| {
            path.as_deref()
                .map(|path| {
                    let target = read_target(path, self.encoding)?;
                    check_spatial(&target.values, &left)?;
                    if let Some(valid) = &target.valid {
                        check_spatial(valid, &left)?;
                    }
                    Ok::<_, rth::RthError>(target)
                })
                .transpose()
        };
        Ok(StereoSample {
            left_target: target(&record.left_target)?,
            right_target: target(&record.right_target)?,
            left,
            right,
        })
    }
}

fn kitti_split(split: Split) -> &'static str {
    if split == Split::Train { "training" } else { "testing" }
}

fn record(
    left: PathBuf,
    right: PathBuf,
    left_target: Option<PathBuf>,
    right_target: Option<PathBuf>,
) -> Result<Record> {
    Ok(Record {
        left: required_file(left)?,
        right: required_file(right)?,
        left_target: left_target.map(required_file).transpose()?,
        right_target: right_target.map(required_file).transpose()?,
    })
}

fn scene_records(
    root: &Path,
    left: &str,
    right: &str,
    left_target: Option<&str>,
    right_target: Option<&str>,
    filter: impl Fn(&Path) -> bool,
) -> Result<Vec<Record>> {
    directories(root)?
        .into_iter()
        .filter(|p| filter(p))
        .map(|scene| {
            record(
                scene.join(left),
                scene.join(right),
                left_target.map(|p| scene.join(p)),
                right_target.map(|p| scene.join(p)),
            )
        })
        .collect()
}

fn at_depth(root: &Path, depth: usize) -> Result<Vec<PathBuf>> {
    let mut dirs = vec![root.to_owned()];
    for _ in 0..depth {
        let mut next = Vec::new();
        for dir in dirs {
            next.extend(directories(&dir)?);
        }
        dirs = next;
    }
    Ok(dirs)
}

fn stereo_suffix_pairs(
    records: &mut Vec<Record>,
    root: &Path,
    suffix: [&str; 2],
    target: [&str; 2],
) -> Result<()> {
    for left in files(root, "jpg")? {
        let Some(stem) =
            left.file_name().and_then(|s| s.to_str()).and_then(|s| s.strip_suffix(suffix[0]))
        else {
            continue;
        };
        let right = root.join(format!("{stem}{}", suffix[1]));
        let [left_target, right_target] = target.map(|s| root.join(format!("{stem}{s}")));
        records.push(record(left, right, Some(left_target), Some(right_target))?);
    }
    Ok(())
}

fn read_target(path: &Path, encoding: Encoding) -> Result<Disparity> {
    let (values, valid) = match encoding {
        Encoding::Pfm => (pfm(path, 1)?.f_abs()?, None),
        Encoding::Middlebury => {
            let values = pfm(path, 1)?.f_abs()?;
            let values = values.f_masked_fill(&values.f_isinf()?, 0)?;
            let mask = values.f_gt(0)?.f_squeeze_dim(0)?;
            (values, Some(mask))
        }
        Encoding::Eth3d => {
            (pfm(path, 1)?.f_abs()?, Some(mask(&path.with_file_name("mask0nocc.png"), true)?))
        }
        Encoding::Png(divisor) => {
            let (values, h, w) = gray16(path)?;
            let scaled: Vec<_> = values.iter().map(|&value| f32::from(value) / divisor).collect();
            (Tensor::f_from_slice(&scaled)?.f_view([1, h, w])?, None)
        }
        Encoding::FallingThings => {
            let (depth, h, w) = gray16(path)?;
            let config: serde_json::Value =
                serde_json::from_reader(File::open(path.with_file_name("_camera_settings.json"))?)
                    .map_err(|e| format_error(e.to_string()))?;
            let focal = config["camera_settings"][0]["intrinsic_settings"]["fx"]
                .as_f64()
                .filter(|f| f.is_finite() && *f > 0.0)
                .ok_or_else(|| format_error("invalid Falling Things focal length"))?;
            let disparity: Vec<_> =
                depth.iter().map(|&v| (600.0 * focal / f64::from(v)) as f32).collect();
            (Tensor::f_from_slice(&disparity)?.f_view([1, h, w])?, None)
        }
        Encoding::Sintel => {
            let DynamicImage::ImageRgb8(img) = crate::io::image::decode(path)? else {
                return Err(format_error("Sintel disparity requires RGB8 PNG"));
            };
            let values: Vec<_> = img
                .pixels()
                .map(|p| f32::from(p[0]) * 4.0 + f32::from(p[1]) / 64.0 + f32::from(p[2]) / 16384.0)
                .collect();
            let values = Tensor::f_from_slice(&values)?.f_view([
                1,
                i64::from(img.height()),
                i64::from(img.width()),
            ])?;
            let scene = path.parent().ok_or_else(|| format_error("missing Sintel scene"))?;
            let root = scene
                .parent()
                .and_then(Path::parent)
                .ok_or_else(|| format_error("missing Sintel disparity directory"))?;
            let scene_name = file_name(scene)?;
            let frame_name = file_name(path)?;
            let other = |dir: &str| root.join(dir).join(scene_name).join(frame_name);
            let occlusion = mask(&other("occlusions"), false)?;
            let out_of_frame = mask(&other("outofframe"), false)?;
            check_spatial(&occlusion, &values)?;
            check_spatial(&out_of_frame, &values)?;
            (values, Some(occlusion.f_logical_and(&out_of_frame)?))
        }
    };
    Ok(Disparity { values, valid })
}

fn gray16(path: &Path) -> Result<(Vec<u16>, i64, i64)> {
    let DynamicImage::ImageLuma16(img) = crate::io::image::decode(path)? else {
        return Err(format_error("disparity requires a 16-bit grayscale PNG"));
    };
    let (h, w) = (i64::from(img.height()), i64::from(img.width()));
    Ok((img.into_raw(), h, w))
}

fn mask(path: &Path, nonzero: bool) -> Result<Tensor> {
    let img = crate::io::image::decode(path)?.into_luma8();
    let values: Vec<_> = img.as_raw().iter().map(|&v| (v != 0) == nonzero).collect();
    Tensor::f_from_slice(&values)?.f_view([i64::from(img.height()), i64::from(img.width())])
}
