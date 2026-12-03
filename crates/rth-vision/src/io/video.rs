//! Video and audio I/O through the FFmpeg and FFprobe executables.
//!
//! Readers operate on local files. Open a [VideoReader] once to reuse its
//! frame index across reads. RGB frames retain the stored width and height.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use rth::{Kind, Result, RthError, Tensor};
use serde::Deserialize;

use crate::error::{external_error, with_path};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoLayout {
    /// Time, channel, height, width.
    Tchw,
    /// Time, height, width, channel.
    Thwc,
}

/// Rational number of seconds per native video timestamp tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeBase {
    pub numerator: u64,
    pub denominator: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoTimestamp {
    /// Presentation timestamp in the video time base, when supplied by FFprobe.
    pub pts: Option<i64>,
    /// Presentation timestamp in seconds on the source media timeline.
    pub seconds: f64,
    /// Frame duration reported by the source, if available.
    pub duration: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioMetadata {
    pub channels: usize,
    pub sample_rate: u32,
}

#[derive(Debug, Clone)]
pub struct VideoMetadata {
    pub width: i64,
    pub height: i64,
    pub time_base: Option<TimeBase>,
    /// Average frame rate from the stream or estimated from its timestamps.
    pub frame_rate: Option<f64>,
    pub audio: Option<AudioMetadata>,
    pub timestamps: Vec<VideoTimestamp>,
}

impl VideoMetadata {
    pub(crate) fn end_of_frame(&self, index: usize) -> f64 {
        let frame = &self.timestamps[index];
        self.timestamps.get(index + 1).map(|next| next.seconds).unwrap_or_else(|| {
            frame.seconds + frame.duration.unwrap_or(1.0 / self.frame_rate.unwrap_or(1.0))
        })
    }
}

/// Selects frames in a half-open interval on the original media timeline.
/// Unset bounds decode to the beginning or end of the selected streams.
#[derive(Debug, Clone, Copy)]
pub struct VideoReadOptions {
    pub start: Option<f64>,
    pub end: Option<f64>,
    pub layout: VideoLayout,
    pub audio: bool,
}

impl Default for VideoReadOptions {
    fn default() -> Self {
        Self { start: None, end: None, layout: VideoLayout::Thwc, audio: true }
    }
}

#[derive(Debug)]
pub struct DecodedVideo {
    /// RGB byte frames in the requested layout.
    pub video: Tensor,
    /// Float32 audio in `[channels, samples]`, if requested and available.
    pub audio: Option<Tensor>,
    pub audio_sample_rate: Option<u32>,
    /// Original source timestamp for each returned frame.
    pub timestamps: Vec<VideoTimestamp>,
    pub frame_rate: Option<f64>,
}

#[derive(Debug)]
pub struct VideoReader {
    path: PathBuf,
    metadata: VideoMetadata,
}

impl VideoReader {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        with_path("open video", path, || {
            let path = fs::canonicalize(path)?;
            if !fs::metadata(&path)?.is_file() {
                return Err(format_error("video source must be a local file"));
            }
            let metadata = probe(&path)?;
            Ok(Self { path, metadata })
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self) -> &VideoMetadata {
        &self.metadata
    }

    pub fn read(&self, options: VideoReadOptions) -> Result<DecodedVideo> {
        check_bounds(options.start, options.end)?;
        let all = &self.metadata.timestamps;
        let start =
            options.start.map_or(0, |start| all.partition_point(|frame| frame.seconds < start));
        let end =
            options.end.map_or(all.len(), |end| all.partition_point(|frame| frame.seconds < end));
        let video = self.read_indices(&(start..end).collect::<Vec<_>>(), options.layout)?;
        let audio = if options.audio { self.read_audio(options.start, options.end)? } else { None };
        let audio_sample_rate =
            audio.as_ref().and(self.metadata.audio.map(|audio| audio.sample_rate));
        Ok(DecodedVideo {
            video,
            audio,
            audio_sample_rate,
            timestamps: all[start..end].to_vec(),
            frame_rate: self.metadata.frame_rate,
        })
    }

    pub(crate) fn read_indices(&self, frames: &[usize], layout: VideoLayout) -> Result<Tensor> {
        if frames.last().is_some_and(|&index| index >= self.metadata.timestamps.len())
            || frames.windows(2).any(|pair| pair[0] > pair[1])
        {
            return Err(format_error("video frame indices must be ordered and within the stream"));
        }
        decode_frames(self, frames, layout)
    }

    pub(crate) fn read_audio(
        &self,
        start: Option<f64>,
        end: Option<f64>,
    ) -> Result<Option<Tensor>> {
        check_bounds(start, end)?;
        self.metadata.audio.map(|audio| decode_audio(&self.path, start, end, audio)).transpose()
    }
}

/// Opens and decodes a local video file.
pub fn read_video(path: impl AsRef<Path>, options: VideoReadOptions) -> Result<DecodedVideo> {
    VideoReader::open(path)?.read(options)
}

/// Returns the original frame timestamps, time base, and stream metadata.
pub fn read_video_timestamps(path: impl AsRef<Path>) -> Result<VideoMetadata> {
    Ok(VideoReader::open(path)?.metadata)
}

fn check_bounds(start: Option<f64>, end: Option<f64>) -> Result<()> {
    if start.into_iter().chain(end).any(|time| !time.is_finite())
        || matches!((start, end), (Some(start), Some(end)) if start > end)
    {
        return Err(format_error("video bounds must be finite and in ascending order"));
    }
    Ok(())
}

fn format_error(message: impl Into<String>) -> RthError {
    RthError::FileFormat(message.into())
}
#[derive(Deserialize)]
struct Probe {
    streams: Vec<Stream>,
}

#[derive(Deserialize)]
struct Stream {
    codec_type: String,
    width: Option<i64>,
    height: Option<i64>,
    avg_frame_rate: Option<String>,
    time_base: Option<String>,
    channels: Option<usize>,
    sample_rate: Option<String>,
}

#[derive(Deserialize)]
struct Frames {
    #[serde(default)]
    frames: Vec<Frame>,
}

#[derive(Deserialize)]
struct Frame {
    best_effort_timestamp: Option<i64>,
    best_effort_timestamp_time: Option<String>,
    duration_time: Option<String>,
    pkt_duration_time: Option<String>,
}

fn probe(path: &Path) -> Result<VideoMetadata> {
    let mut command = Command::new("ffprobe");
    command
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,time_base,channels,sample_rate",
            "-of",
            "json",
            "-i",
        ])
        .arg(path);
    let streams: Probe = serde_json::from_slice(&process(&mut command, path)?.stdout)
        .map_err(|error| external_error("parse ffprobe stream metadata", error))?;
    let video = streams
        .streams
        .iter()
        .find(|stream| stream.codec_type == "video")
        .ok_or_else(|| format_error(format!("no video stream in {}", path.display())))?;
    let (width, height) = video
        .width
        .zip(video.height)
        .filter(|&(width, height)| width > 0 && height > 0)
        .ok_or_else(|| format_error("invalid video frame dimensions"))?;
    let frame_rate = ratio(video.avg_frame_rate.as_deref()).map(|(n, d)| n as f64 / d as f64);
    let time_base = ratio(video.time_base.as_deref())
        .map(|(numerator, denominator)| TimeBase { numerator, denominator });
    let audio =
        streams.streams.iter().find(|stream| stream.codec_type == "audio").and_then(|stream| {
            let sample_rate = stream.sample_rate.as_deref()?.parse::<u32>().ok()?;
            let channels = stream.channels?;
            (sample_rate > 0 && channels > 0 && channels <= i32::MAX as usize)
                .then_some(AudioMetadata { channels, sample_rate })
        });

    let mut command = Command::new("ffprobe");
    command.args([
        "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp,best_effort_timestamp_time,duration_time,pkt_duration_time",
        "-of", "json", "-i",
    ]).arg(path);
    let decoded: Frames = serde_json::from_slice(&process(&mut command, path)?.stdout)
        .map_err(|error| external_error("parse ffprobe frame metadata", error))?;
    let mut timestamps: Vec<VideoTimestamp> = Vec::with_capacity(decoded.frames.len());
    for frame in decoded.frames {
        let pts = frame.best_effort_timestamp;
        let seconds = pts
            .zip(time_base)
            .map(|(pts, base)| pts as f64 * base.numerator as f64 / base.denominator as f64)
            .or_else(|| seconds_from_str(frame.best_effort_timestamp_time.as_deref()))
            .or_else(|| {
                frame_rate.map(|fps| timestamps.last().map_or(0.0, |prev| prev.seconds + 1.0 / fps))
            })
            .ok_or_else(|| format_error("video frame has no usable timestamp"))?;
        if timestamps.last().is_some_and(|prev| prev.seconds > seconds) {
            return Err(format_error("video timestamps are not monotonically increasing"));
        }
        let duration = seconds_from_str(frame.duration_time.as_deref())
            .or_else(|| seconds_from_str(frame.pkt_duration_time.as_deref()))
            .filter(|&time| time > 0.0);
        timestamps.push(VideoTimestamp { pts, seconds, duration });
    }
    let frame_rate = frame_rate.or_else(|| {
        let span = timestamps.last()?.seconds - timestamps.first()?.seconds;
        (span > 0.0).then(|| (timestamps.len() - 1) as f64 / span)
    });
    Ok(VideoMetadata { width, height, time_base, frame_rate, audio, timestamps })
}

fn ratio(value: Option<&str>) -> Option<(u64, u64)> {
    let (numerator, denominator) = value?.split_once('/')?;
    let (numerator, denominator) = (numerator.parse().ok()?, denominator.parse().ok()?);
    (numerator > 0 && denominator > 0).then_some((numerator, denominator))
}

fn seconds_from_str(value: Option<&str>) -> Option<f64> {
    value?.parse::<f64>().ok().filter(|seconds| seconds.is_finite())
}

fn process(command: &mut Command, path: &Path) -> Result<Output> {
    let output = command.output().map_err(|e| {
        external_error(
            format!("start {} for {}", command.get_program().to_string_lossy(), path.display()),
            e,
        )
    })?;
    if !output.status.success() {
        return Err(format_error(format!(
            "{} failed for {} with {}: {}",
            command.get_program().to_string_lossy(),
            path.display(),
            output.status,
            String::from_utf8_lossy(&output.stderr).trim(),
        )));
    }
    Ok(output)
}

fn decode_frames(reader: &VideoReader, frames: &[usize], layout: VideoLayout) -> Result<Tensor> {
    let VideoMetadata { width, height, .. } = reader.metadata;
    if frames.is_empty() {
        return Tensor::f_zeros(
            match layout {
                VideoLayout::Tchw => [0, 3, height, width],
                VideoLayout::Thwc => [0, height, width, 3],
            },
            (Kind::Uint8, rth::Device::Cpu),
        );
    }
    let start = frames[0];
    let end = frames[frames.len() - 1];
    let count = end - start + 1;
    let frame_size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| format_error("video frame size overflow"))?;
    let expected =
        frame_size.checked_mul(count).ok_or_else(|| format_error("video clip size overflow"))?;
    let path = &reader.path;
    let mut command = Command::new("ffmpeg");
    command
        .args(["-v", "error", "-nostdin", "-threads", "1", "-noautorotate", "-i"])
        .arg(path)
        .args([
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-vf",
            &format!("select=between(n\\,{start}\\,{end})"),
            "-fps_mode",
            "passthrough",
            "-frames:v",
            &count.to_string(),
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "pipe:1",
        ]);
    let output = process(&mut command, path)?.stdout;
    if output.len() != expected {
        return Err(format_error(format!(
            "decoded {} bytes instead of {expected} from {}",
            output.len(),
            path.display()
        )));
    }
    let video = Tensor::f_from_slice(&output)?.f_view([count as i64, height, width, 3])?;
    let video = if count == frames.len() && frames.iter().copied().eq(start..=end) {
        video
    } else {
        let indices: Vec<_> = frames.iter().map(|&frame| (frame - start) as i64).collect();
        video.f_index_select(0, &Tensor::f_from_slice(&indices)?)?
    };
    match layout {
        VideoLayout::Tchw => video.f_permute([0, 3, 1, 2]),
        VideoLayout::Thwc => Ok(video),
    }
}

fn decode_audio(
    path: &Path,
    start: Option<f64>,
    end: Option<f64>,
    metadata: AudioMetadata,
) -> Result<Tensor> {
    let AudioMetadata { channels, sample_rate: rate } = metadata;
    if matches!((start, end), (Some(start), Some(end)) if start == end) {
        return Tensor::f_zeros([channels as i64, 0], (Kind::Float, rth::Device::Cpu));
    }
    let mut command = Command::new("ffmpeg");
    command.args(["-v", "error", "-nostdin", "-copyts", "-i"]).arg(path);
    command.args(["-map", "0:a:0", "-vn", "-sn"]);
    let mut trim = Vec::new();
    if let Some(start) = start {
        trim.push(format!("start={start:.9}"));
    }
    if let Some(end) = end {
        trim.push(format!("end={end:.9}"));
    }
    if !trim.is_empty() {
        command.args(["-af", &format!("atrim={}", trim.join(":"))]);
    }
    command.args(["-f", "f32le", "-ar", &rate.to_string(), "-ac", &channels.to_string(), "pipe:1"]);
    let output = process(&mut command, path)?.stdout;
    if output.len() % (channels * 4) != 0 {
        return Err(format_error("audio decoder returned an incomplete sample"));
    }
    let values: Vec<_> =
        output.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect();
    Tensor::f_from_slice(&values)?
        .f_view([(values.len() / channels) as i64, channels as i64])?
        .f_transpose(0, 1)
}
