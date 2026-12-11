//! Indexed video clips and datasets using the FFmpeg and FFprobe executables.
//!
//! Construction probes video timestamps once. Frames and optional audio are
//! decoded lazily when the loader retrieves a clip.

use std::collections::{BTreeSet, HashSet};
use std::ffi::OsString;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;

use rth::{Kind, Result, Tensor};
use serde::Deserialize;

use super::data::{Dataset, invalid_index};
use super::folder::{collect_files, has_extension};
use super::geometry_files::{directories, file_name, format_error};
use crate::io::video::VideoReader;

pub use crate::io::video::VideoLayout;

#[derive(Debug, Clone, Copy)]
pub struct ClipOptions {
    pub frames_per_clip: usize,
    pub step_between_clips: usize,
    pub frame_rate: Option<f64>,
    pub layout: VideoLayout,
    pub audio: bool,
}

impl ClipOptions {
    pub fn new(frames_per_clip: usize) -> Self {
        Self {
            frames_per_clip,
            step_between_clips: 1,
            frame_rate: None,
            layout: VideoLayout::Tchw,
            audio: true,
        }
    }

    fn validate(self) -> Result<()> {
        if self.frames_per_clip == 0
            || self.step_between_clips == 0
            || self.frame_rate.is_some_and(|fps| !fps.is_finite() || fps <= 0.0)
        {
            return Err(format_error("clip length, step and optional frame rate must be positive"));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct VideoSource {
    pub path: PathBuf,
    pub label: i64,
}

#[derive(Debug)]
pub struct VideoSample {
    pub video: Tensor,
    /// Decoded float audio in `[channels, samples]`, when requested and present.
    pub audio: Option<Tensor>,
    pub audio_sample_rate: Option<u32>,
    pub label: i64,
    pub video_index: usize,
    pub start_time: f64,
    pub frame_rate: f64,
}

#[derive(Debug)]
struct Timeline {
    source: VideoSource,
    reader: VideoReader,
    frame_rate: f64,
    frame_indices: Vec<usize>,
    clip_count: usize,
}

impl Timeline {
    fn new(mut source: VideoSource, options: ClipOptions) -> Result<Self> {
        let reader = VideoReader::open(&source.path)?;
        source.path = reader.path().to_owned();
        let metadata = reader.metadata();
        let frame_rate = metadata.frame_rate.or(options.frame_rate).unwrap_or(1.0);
        let timestamps = &metadata.timestamps;
        let frame_indices =
            if let (Some(fps), Some(first)) = (options.frame_rate, timestamps.first()) {
                let end = metadata.end_of_frame(timestamps.len() - 1);
                let frames = ((end - first.seconds) * fps + 1e-7).floor();
                if !frames.is_finite() || frames >= usize::MAX as f64 {
                    return Err(format_error("resampled video frame count overflow"));
                }
                let mut indices = Vec::new();
                indices
                    .try_reserve_exact(frames as usize)
                    .map_err(|_| format_error("too many resampled video frames"))?;
                indices.extend((0..frames as usize).map(|n| {
                    timestamps
                        .partition_point(|t| t.seconds <= first.seconds + n as f64 / fps + 1e-7)
                        .saturating_sub(1)
                }));
                indices
            } else {
                (0..timestamps.len()).collect()
            };
        let clip_count = frame_indices
            .len()
            .checked_sub(options.frames_per_clip)
            .map(|extra| extra / options.step_between_clips + 1)
            .unwrap_or(0);
        Ok(Self { source, reader, frame_rate, frame_indices, clip_count })
    }
}

/// Consecutive clips over a collection of videos.
#[derive(Debug)]
pub struct VideoClips {
    videos: Vec<Timeline>,
    ends: Vec<usize>,
    options: ClipOptions,
}

impl VideoClips {
    pub fn new(
        sources: impl IntoIterator<Item = VideoSource>,
        options: ClipOptions,
    ) -> Result<Self> {
        options.validate()?;
        let mut videos = Vec::new();
        let mut ends = Vec::new();
        let mut count = 0usize;
        for source in sources {
            let video = Timeline::new(source, options)?;
            count = count
                .checked_add(video.clip_count)
                .ok_or_else(|| format_error("clip index overflow"))?;
            ends.push(count);
            videos.push(video);
        }
        Ok(Self { videos, ends, options })
    }

    /// Counts in source order, including videos too short to produce a clip.
    pub fn clip_counts(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.videos.iter().map(|video| video.clip_count)
    }

    pub fn sources(&self) -> impl ExactSizeIterator<Item = &VideoSource> {
        self.videos.iter().map(|video| &video.source)
    }

    /// Source metadata in the same order as [Self::sources].
    pub fn source_metadata(
        &self,
    ) -> impl ExactSizeIterator<Item = &crate::io::video::VideoMetadata> {
        self.videos.iter().map(|video| video.reader.metadata())
    }

    /// Source presentation timestamps in clip order. Frame-rate conversion
    /// may repeat a source timestamp when a frame is reused.
    pub fn clip_timestamps(&self, index: usize) -> Result<Vec<crate::io::video::VideoTimestamp>> {
        let (video, clip) = self.clip_location(index)?;
        let timeline = &self.videos[video];
        let start = clip * self.options.step_between_clips;
        let end = start + self.options.frames_per_clip;
        let timestamps = &timeline.reader.metadata().timestamps;
        Ok(timeline.frame_indices[start..end].iter().map(|&index| timestamps[index]).collect())
    }

    pub fn clip_location(&self, index: usize) -> Result<(usize, usize)> {
        if index >= self.len() {
            return Err(invalid_index(index));
        }
        let video = self.ends.partition_point(|&end| end <= index);
        let offset = video.checked_sub(1).map(|n| self.ends[n]).unwrap_or(0);
        Ok((video, index - offset))
    }
}

impl Dataset for VideoClips {
    type Sample = VideoSample;

    fn len(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let (video_index, clip) = self.clip_location(index)?;
        let timeline = &self.videos[video_index];
        let start = clip * self.options.step_between_clips;
        let end = start + self.options.frames_per_clip;
        let frames = &timeline.frame_indices[start..end];
        let video = timeline.reader.read_indices(frames, self.options.layout)?;
        let metadata = timeline.reader.metadata();
        let timestamps = &metadata.timestamps;
        let first_time = timestamps[0].seconds;
        let (start_time, end_time) = match self.options.frame_rate {
            Some(fps) => (first_time + start as f64 / fps, first_time + end as f64 / fps),
            None => {
                let last = frames[frames.len() - 1];
                (timestamps[frames[0]].seconds, metadata.end_of_frame(last))
            }
        };
        let (audio, audio_sample_rate) = if self.options.audio {
            (
                timeline.reader.read_audio(Some(start_time), Some(end_time))?,
                metadata.audio.map(|audio| audio.sample_rate),
            )
        } else {
            (None, None)
        };
        Ok(VideoSample {
            video,
            audio,
            audio_sample_rate,
            label: timeline.source.label,
            video_index,
            start_time,
            frame_rate: self.options.frame_rate.unwrap_or(timeline.frame_rate),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub enum KineticsSplit {
    Train,
    Validation,
    Test,
}

impl KineticsSplit {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "val",
            Self::Test => "test",
        }
    }
}

/// Official Kinetics archive releases.
#[derive(Debug, Clone, Copy)]
pub enum KineticsRelease {
    K400,
    K600,
    K700,
}

impl KineticsRelease {
    fn release(self) -> (&'static str, &'static str) {
        match self {
            Self::K400 => ("400", "k400"),
            Self::K600 => ("600", "k600"),
            Self::K700 => ("700_2020", "k700_2020"),
        }
    }
}

/// Class-labelled clips loaded from the extracted Kinetics, UCF101 or HMDB51 layout.
#[derive(Debug)]
pub struct VideoDataset {
    pub classes: Vec<OsString>,
    pub clips: VideoClips,
}

impl VideoDataset {
    pub fn kinetics(
        root: impl AsRef<Path>,
        split: KineticsSplit,
        options: ClipOptions,
    ) -> Result<Self> {
        let root = root.as_ref().join(split.name());
        let (classes, sources) = scan_classes(&root, &["avi", "mp4"])?;
        Self::from_records(classes, sources, options)
    }

    /// Opens official Kinetics CSV annotations and extracted MP4 files. Both flat
    /// archives and class folders are supported without moving any video files.
    pub fn kinetics_from_annotations(
        root: impl AsRef<Path>,
        annotations: impl AsRef<Path>,
        options: ClipOptions,
    ) -> Result<Self> {
        #[derive(Deserialize)]
        struct Row {
            label: String,
            youtube_id: String,
            time_start: u32,
            time_end: u32,
        }
        let root = root.as_ref();
        let mut csv = csv::Reader::from_path(annotations).map_err(csv_error)?;
        let mut records = Vec::new();
        let mut classes = BTreeSet::new();
        for row in csv.deserialize::<Row>() {
            let row = row.map_err(csv_error)?;
            let label = row.label.replace(' ', "_").replace(['\'', '(', ')'], "");
            let file = format!("{}_{:06}_{:06}.mp4", row.youtube_id, row.time_start, row.time_end);
            if !normal_component(&label) || !normal_component(&file) {
                return Err(format_error("invalid Kinetics annotation path"));
            }
            let flat = root.join(&file);
            let path = if flat.is_file() { flat } else { root.join(&label).join(file) };
            if path.is_file() {
                records.push((label.clone(), path));
            }
            classes.insert(label);
        }
        let classes: Vec<_> = classes.into_iter().collect();
        records.sort_unstable();
        records.dedup();
        let sources = records
            .into_iter()
            .map(|(label, path)| VideoSource {
                path,
                label: classes.binary_search(&label).unwrap() as i64,
            })
            .collect();
        Self::from_records(classes.into_iter().map(OsString::from).collect(), sources, options)
    }

    /// Downloads and extracts the official split archives before indexing them.
    /// This may transfer hundreds of gigabytes. The archives are retained in `tars`.
    pub fn download_kinetics(
        root: impl AsRef<Path>,
        release: KineticsRelease,
        split: KineticsSplit,
        options: ClipOptions,
    ) -> Result<Self> {
        options.validate()?;
        use super::resources::{download_url, extract_archive};
        let root = root.as_ref();
        let (release, prefix) = release.release();
        let split = split.name();
        let base = format!("https://s3.amazonaws.com/kinetics/{release}");
        let manifest = format!("{prefix}_{split}_path.txt");
        let manifest_path = root.join("files").join(&manifest);
        if !manifest_path.is_file() {
            download_url(&format!("{base}/{split}/{manifest}"), &manifest_path, None)?;
        }
        let media = root.join(split);
        let mut count = 0;
        for url in
            fs::read_to_string(manifest_path)?.lines().map(str::trim).filter(|url| !url.is_empty())
        {
            let filename = url
                .rsplit('/')
                .next()
                .filter(|name| normal_component(name))
                .ok_or_else(|| format_error("invalid Kinetics manifest entry"))?;
            let archive = root.join("tars").join(prefix).join(split).join(filename);
            if !archive.is_file() {
                download_url(url, &archive, None)?;
            }
            let markers = media.join(".archives").join(prefix);
            let marker = markers.join(filename);
            if !marker.is_file() {
                extract_archive(&archive, &media)?;
                fs::create_dir_all(markers)?;
                fs::File::create(marker)?;
            }
            count += 1;
        }
        if count == 0 {
            return Err(format_error("empty Kinetics archive manifest"));
        }
        let annotations = root.join("annotations").join(prefix).join(format!("{split}.csv"));
        if !annotations.is_file() {
            download_url(&format!("{base}/annotations/{split}.csv"), &annotations, None)?;
        }
        Self::kinetics_from_annotations(media, annotations, options)
    }

    pub fn ucf101(
        root: impl AsRef<Path>,
        annotations: impl AsRef<Path>,
        fold: u8,
        train: bool,
        options: ClipOptions,
    ) -> Result<Self> {
        check_fold(fold)?;
        let root = root.as_ref();
        let (classes, mut sources) = scan_classes(root, &["avi"])?;
        let prefix = if train { "train" } else { "test" };
        let rows =
            fs::read_to_string(annotations.as_ref().join(format!("{prefix}list{fold:02}.txt")))?;
        let mut selected = HashSet::new();
        for row in rows.lines() {
            if let Some(path) = row.split_whitespace().next() {
                let path = Path::new(path);
                if !path.components().all(|part| matches!(part, Component::Normal(_))) {
                    return Err(format_error("invalid relative UCF101 annotation path"));
                }
                selected.insert(root.join(path));
            }
        }
        sources.retain(|source| selected.contains(&source.path));
        Self::from_records(classes, sources, options)
    }

    pub fn hmdb51(
        root: impl AsRef<Path>,
        annotations: impl AsRef<Path>,
        fold: u8,
        train: bool,
        options: ClipOptions,
    ) -> Result<Self> {
        check_fold(fold)?;
        let (classes, mut sources) = scan_classes(root.as_ref(), &["avi"])?;
        let mut selected = BTreeSet::new();
        let suffix = format!("_test_split{fold}.txt");
        for entry in fs::read_dir(annotations)? {
            let entry = entry?;
            let name = entry.file_name();
            let Some(class) = name.to_str().and_then(|s| s.strip_suffix(&suffix)) else { continue };
            for row in
                fs::read_to_string(entry.path())?.lines().filter(|row| !row.trim().is_empty())
            {
                let mut fields = row.split_whitespace();
                let (Some(file), Some(tag), None) = (fields.next(), fields.next(), fields.next())
                else {
                    return Err(format_error("invalid HMDB51 annotation row"));
                };
                if tag == if train { "1" } else { "2" } {
                    selected.insert((OsString::from(class), OsString::from(file)));
                }
            }
        }
        sources.retain(|source| {
            source.path.file_name().is_some_and(|name| {
                selected.contains(&(classes[source.label as usize].clone(), name.to_os_string()))
            })
        });
        Self::from_records(classes, sources, options)
    }

    fn from_records(
        classes: Vec<OsString>,
        sources: Vec<VideoSource>,
        options: ClipOptions,
    ) -> Result<Self> {
        if sources.is_empty() {
            return Err(format_error("no videos found in the requested dataset split"));
        }
        Ok(Self { classes, clips: VideoClips::new(sources, options)? })
    }
}

impl Dataset for VideoDataset {
    type Sample = VideoSample;

    fn len(&self) -> usize {
        self.clips.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        self.clips.get(index)
    }
}

fn csv_error(error: csv::Error) -> rth::RthError {
    format_error(error.to_string())
}

fn normal_component(value: &str) -> bool {
    let mut path = Path::new(value).components();
    matches!(path.next(), Some(Component::Normal(name)) if name == value) && path.next().is_none()
}

fn check_fold(fold: u8) -> Result<()> {
    if (1..=3).contains(&fold) {
        Ok(())
    } else {
        Err(format_error("video dataset fold must be 1, 2 or 3"))
    }
}

fn scan_classes(root: &Path, extensions: &[&str]) -> Result<(Vec<OsString>, Vec<VideoSource>)> {
    let mut classes = Vec::new();
    let mut sources = Vec::new();
    for dir in directories(root)? {
        let label = classes.len() as i64;
        classes.push(file_name(&dir)?.to_os_string());
        sources.extend(
            collect_files(&dir, &|path| has_extension(path, extensions))?
                .into_iter()
                .map(|path| VideoSource { path, label }),
        );
    }
    Ok((classes, sources))
}

#[derive(Debug, Clone, Copy)]
pub enum MovingMnistSplit {
    All,
    FirstFrames(usize),
    LastFramesAfter(usize),
}

/// MovingMNIST's NPY sequence array, indexed by video.
#[derive(Debug)]
pub struct MovingMnist {
    videos: Mutex<Tensor>,
    len: usize,
}

impl MovingMnist {
    pub fn download(root: impl AsRef<Path>, split: MovingMnistSplit) -> Result<Self> {
        let root = root.as_ref();
        super::resources::download_url(
            "https://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy",
            root.join("MovingMNIST/mnist_test_seq.npy"),
            Some(super::resources::Checksum::Md5("be083ec986bfe91a449d63653c411eb2")),
        )?;
        Self::open(root, split)
    }

    pub fn open(root: impl AsRef<Path>, split: MovingMnistSplit) -> Result<Self> {
        let videos = Tensor::read_npy(root.as_ref().join("MovingMNIST/mnist_test_seq.npy"))?;
        let shape = videos.size();
        let [frames, count, h, w] = shape.as_slice() else {
            return Err(format_error(
                "MovingMNIST requires a [frames, sequences, height, width] array",
            ));
        };
        if videos.kind() != Kind::Uint8 || *frames <= 0 || *count <= 0 || *h <= 0 || *w <= 0 {
            return Err(format_error("invalid MovingMNIST uint8 array"));
        }
        let videos = match split {
            MovingMnistSplit::All => videos,
            MovingMnistSplit::FirstFrames(n) | MovingMnistSplit::LastFramesAfter(n) => {
                let n =
                    i64::try_from(n).ok().filter(|n| *n > 0 && n < frames).ok_or_else(|| {
                        format_error("MovingMNIST frame split must be inside the sequence")
                    })?;
                if matches!(split, MovingMnistSplit::FirstFrames(_)) {
                    videos.f_narrow(0, 0, n)?
                } else {
                    videos.f_narrow(0, n, frames - n)?
                }
            }
        };
        let videos = videos.f_transpose(0, 1)?.f_unsqueeze(2)?.f_contiguous()?;
        Ok(Self { videos: Mutex::new(videos), len: *count as usize })
    }
}

impl Dataset for MovingMnist {
    type Sample = Tensor;

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Tensor> {
        if index >= self.len {
            return Err(invalid_index(index));
        }
        self.videos
            .lock()
            .map_err(|_| io::Error::other("MovingMNIST data lock poisoned"))?
            .f_get(index as i64)
    }
}
