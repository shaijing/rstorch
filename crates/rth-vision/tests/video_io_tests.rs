use std::{fs, process::Command};

use rth::{Kind, Result};
use rth_vision::{
    datasets::{
        data::Dataset,
        video::{ClipOptions, VideoClips, VideoSource},
    },
    io::video::{VideoLayout, VideoReadOptions, VideoReader, read_video, read_video_timestamps},
};

#[test]
fn video_io_preserves_timestamp_gaps_and_source_offset() -> Result<()> {
    if ["ffmpeg", "ffprobe"].iter().any(|tool| Command::new(tool).arg("-version").output().is_err())
    {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let raw = dir.path().join("frames.rgb");
    let media = dir.path().join("fixture.mkv");
    fs::write(&raw, (0..6u8).flat_map(|n| [n * 10; 48]).collect::<Vec<_>>())?;
    let out = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "4x4",
            "-framerate",
            "5",
            "-i",
        ])
        .arg(&raw)
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=8000:duration=1.2",
            "-vf",
            "select=not(eq(n\\,1)+eq(n\\,4))",
            "-fps_mode",
            "passthrough",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            "-threads",
            "1",
            "-output_ts_offset",
            "4",
        ])
        .arg(&media)
        .output()?;
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));

    let reader = VideoReader::open(&media)?;
    assert_eq!(
        reader.metadata().timestamps.iter().map(|t| t.seconds).collect::<Vec<_>>(),
        [4.0, 4.4, 4.6, 5.0]
    );
    assert_eq!(reader.metadata().timestamps[0].pts, Some(4000));
    assert_eq!(reader.metadata().time_base.unwrap().denominator, 1000);
    assert_eq!(read_video_timestamps(&media)?.timestamps, reader.metadata().timestamps);

    let options = VideoReadOptions {
        start: Some(4.2),
        end: Some(5.0),
        layout: VideoLayout::Tchw,
        audio: true,
    };
    let range = reader.read(options)?;
    assert_eq!(range.video.size(), [2, 3, 4, 4]);
    assert_eq!(range.video.kind(), Kind::Uint8);
    assert_eq!(range.video.int64_value(&[0, 0, 0, 0]), 20);
    assert_eq!(range.video.int64_value(&[1, 0, 0, 0]), 30);
    assert_eq!(range.timestamps.iter().map(|t| t.seconds).collect::<Vec<_>>(), [4.4, 4.6]);
    assert_eq!(range.audio_sample_rate, Some(8000));
    assert_eq!(range.audio.unwrap().size(), [1, 6400]);

    let short = reader.read(VideoReadOptions { start: Some(4.2), end: Some(4.3), ..options })?;
    assert_eq!(short.video.size(), [0, 3, 4, 4]);
    assert!(short.timestamps.is_empty());
    assert_eq!(short.audio.unwrap().size(), [1, 800]);
    let empty = reader.read(VideoReadOptions { start: Some(4.2), end: Some(4.2), ..options })?;
    assert_eq!(empty.video.size(), [0, 3, 4, 4]);
    assert_eq!(empty.audio.unwrap().size(), [1, 0]);
    assert!(reader.read(VideoReadOptions { start: Some(5.0), end: Some(4.0), ..options }).is_err());

    let all = read_video(&media, VideoReadOptions { audio: false, ..Default::default() })?;
    assert_eq!(all.video.size(), [4, 4, 4, 3]);
    assert!(all.audio.is_none());

    let clips = VideoClips::new([VideoSource { path: media, label: 42 }], ClipOptions::new(2))?;
    assert_eq!(clips.len(), 3);
    assert_eq!(clips.source_metadata().next().unwrap().timestamps, all.timestamps);
    assert_eq!(
        clips.clip_timestamps(2)?.iter().map(|stamp| stamp.seconds).collect::<Vec<_>>(),
        [4.6, 5.0]
    );
    let last = clips.get(2)?;
    assert_eq!(last.label, 42);
    assert_eq!(last.start_time, 4.6);
    assert_eq!(last.video.int64_value(&[1, 0, 0, 0]), 50);
    Ok(())
}
