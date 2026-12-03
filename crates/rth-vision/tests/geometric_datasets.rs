use std::{fs, path::Path, process::Command};

use image::{ImageBuffer, Luma, Rgb, RgbImage};
use rth::{Result, Tensor};
use rth_vision::datasets::{
    data::{collate_vec, DataLoader, Dataset},
    optical_flow::{FlowDataset, RenderPass, Split},
    samplers::{
        DistributedClipSampler, RandomClipSampler, Sampler, SequentialSampler, UniformClipSampler,
    },
    stereo_matching::StereoDataset,
    video::{ClipOptions, KineticsSplit, MovingMnist, MovingMnistSplit, VideoDataset},
};

fn rgb(path: &Path, width: u32, height: u32, byte: u8) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    RgbImage::from_pixel(width, height, Rgb([byte; 3])).save(path).unwrap();
}

#[test]
fn sintel_indexes_train_targets_and_test_pairs() -> Result<()> {
    let root = tempfile::tempdir()?;
    for split in ["training", "test"] {
        let dir = root.path().join("Sintel").join(split).join("clean/scene");
        rgb(&dir.join("frame_0001.png"), 2, 1, 10);
        rgb(&dir.join("frame_0002.png"), 2, 1, 99);
    }
    let flow = root.path().join("Sintel/training/flow/scene/frame_0001.flo");
    fs::create_dir_all(flow.parent().unwrap())?;
    let mut data = b"PIEH".to_vec();
    data.extend(2i32.to_le_bytes());
    data.extend(1i32.to_le_bytes());
    for value in [1.0f32, -2.0, 3.0, -4.0] {
        data.extend(value.to_le_bytes());
    }
    fs::write(flow, data)?;
    let train = FlowDataset::sintel(root.path(), Split::Train, RenderPass::Clean)?;
    assert_eq!(train.len(), 1);
    let sample = train.get(0)?;
    assert_eq!(sample.first.int64_value(&[0, 0, 0]), 10);
    assert_eq!(sample.second.int64_value(&[0, 0, 0]), 99);
    assert_eq!(Vec::<f32>::try_from(sample.flow.unwrap().reshape([-1]))?, [1., 3., -2., -4.]);
    assert!(train.get(1).is_err());
    let test = FlowDataset::sintel(root.path(), Split::Test, RenderPass::Clean)?;
    assert!(test.get(0)?.flow.is_none());
    Ok(())
}

#[test]
fn kitti_png_preserves_flow_disparity_and_mask_bits() -> Result<()> {
    let root = tempfile::tempdir()?;
    let entry = root.path().join("KittiFlow/training");
    for suffix in ["10", "11"] {
        rgb(&entry.join(format!("image_2/000000_{suffix}.png")), 2, 1, 1);
    }
    fs::create_dir(entry.join("flow_occ"))?;
    ImageBuffer::<Rgb<u16>, _>::from_raw(2, 1, vec![32832, 32640, 1, 32768, 32896, 0])
        .unwrap()
        .save(entry.join("flow_occ/000000_10.png"))
        .unwrap();
    let sample = FlowDataset::kitti(root.path(), Split::Train)?.get(0)?;
    assert_eq!(Vec::<f32>::try_from(sample.flow.unwrap().reshape([-1]))?, [1., 0., -2., 2.]);
    assert_eq!(Vec::<bool>::try_from(sample.valid.unwrap().reshape([-1]))?, [true, false]);

    let entry = root.path().join("Kitti2012/training");
    for camera in ["colored_0", "colored_1"] {
        rgb(&entry.join(camera).join("000000_10.png"), 2, 1, 1);
    }
    fs::create_dir(entry.join("disp_noc"))?;
    ImageBuffer::<Luma<u16>, _>::from_raw(2, 1, vec![256, 640])
        .unwrap()
        .save(entry.join("disp_noc/000000_10.png"))
        .unwrap();
    let sample = StereoDataset::kitti_2012(root.path(), Split::Train)?.get(0)?;
    assert_eq!(Vec::<f32>::try_from(sample.left_target.unwrap().values.reshape([-1]))?, [1., 2.5]);
    assert!(sample.right_target.is_none());
    Ok(())
}

#[test]
fn stereo_pfm_restores_top_down_row_order() -> Result<()> {
    let root = tempfile::tempdir()?;
    let scene = root.path().join("carla-highres/trainingF/one");
    rgb(&scene.join("im0.png"), 1, 2, 1);
    rgb(&scene.join("im1.png"), 1, 2, 2);
    for (name, top, bottom, little) in
        [("disp0GT.pfm", 1.0f32, -2.0f32, true), ("disp1GT.pfm", -3.0, 4.0, false)]
    {
        let mut contents =
            if little { b"Pf\n1 2\n-1\n".to_vec() } else { b"Pf\n1 2\n1\n".to_vec() };
        for val in [bottom, top] {
            contents.extend(if little { val.to_le_bytes() } else { val.to_be_bytes() });
        }
        fs::write(scene.join(name), contents)?;
    }
    let data = StereoDataset::carla(root.path())?;
    let loader = DataLoader::new(data, 1, collate_vec)?.num_workers(2);
    let mut samples = loader.iter()?.next().unwrap()?;
    let value = samples.pop().unwrap();
    assert_eq!(Vec::<f32>::try_from(value.left_target.unwrap().values.reshape([-1]))?, [1., 2.]);
    assert_eq!(Vec::<f32>::try_from(value.right_target.unwrap().values.reshape([-1]))?, [3., 4.]);
    Ok(())
}

#[test]
fn moving_mnist_splits_the_time_axis() -> Result<()> {
    let root = tempfile::tempdir()?;
    let directory = root.path().join("MovingMNIST");
    fs::create_dir(&directory)?;
    Tensor::from_slice(&[0u8, 1, 2, 3, 4, 5])
        .view([3, 2, 1, 1])
        .write_npy(directory.join("mnist_test_seq.npy"))?;
    let data = MovingMnist::open(root.path(), MovingMnistSplit::LastFramesAfter(1))?;
    assert_eq!(data.len(), 2);
    assert_eq!(data.get(1)?.size(), [2, 1, 1, 1]);
    assert_eq!(Vec::<u8>::try_from(data.get(1)?.reshape([-1]))?, [3, 5]);
    Ok(())
}

#[test]
fn distributed_clip_sampler_keeps_groups_together() -> Result<()> {
    let outputs = [
        DistributedClipSampler::new(SequentialSampler, 4, 0, 2, false)?,
        DistributedClipSampler::new(SequentialSampler, 4, 1, 2, false)?,
        DistributedClipSampler::new(SequentialSampler, 4, 2, 2, false)?,
        DistributedClipSampler::new(SequentialSampler, 4, 3, 2, false)?,
    ]
    .map(|sampler| sampler.indices(14).collect::<Vec<_>>());
    assert_eq!(outputs, [[0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13], [6, 7, 0, 1]]);
    let sampler = DistributedClipSampler::new(SequentialSampler, 3, 2, 2, false)?;
    assert_eq!(sampler.indices(0).count(), 0);
    assert_eq!(sampler.indices(1).collect::<Vec<_>>(), [0, 0]);
    Ok(())
}

#[test]
fn kinetics_decodes_clip_frames_and_resamples() -> Result<()> {
    if ["ffmpeg", "ffprobe"].iter().any(|tool| Command::new(tool).arg("-version").output().is_err())
    {
        return Ok(());
    }
    let root = tempfile::tempdir()?;
    let class = root.path().join("train/playing");
    fs::create_dir_all(&class)?;
    let frames = root.path().join("frames.rgb");
    fs::write(&frames, (0..6u8).flat_map(|n| [n * 10; 48]).collect::<Vec<_>>())?;
    let video = class.join("one.avi");
    let output = Command::new("ffmpeg")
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
            "4",
            "-i",
        ])
        .arg(&frames)
        .args([
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=8000:duration=1.5",
            "-c:v",
            "ffv1",
            "-c:a",
            "pcm_s16le",
            "-threads",
            "1",
            "-shortest",
        ])
        .arg(&video)
        .output()?;
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let mut options = ClipOptions::new(2);
    options.frame_rate = Some(2.0);
    let data = VideoDataset::kinetics(root.path(), KineticsSplit::Train, options)?;
    assert_eq!(data.len(), 2);
    assert_eq!(data.clips.clip_location(1)?, (0, 1));
    let clip = data.get(1)?;
    assert_eq!(clip.video.size(), [2, 3, 4, 4]);
    assert_eq!(clip.video.int64_value(&[0, 0, 0, 0]), 20);
    assert_eq!(clip.video.int64_value(&[1, 0, 0, 0]), 40);
    assert_eq!(clip.start_time, 0.5);
    assert_eq!(clip.audio_sample_rate, Some(8000));
    let audio = clip.audio.unwrap();
    assert_eq!(audio.size()[0], 1);
    assert_eq!(audio.size()[1], 8000);
    assert!(audio.abs().max().double_value(&[]) > 0.01);
    assert_eq!(
        UniformClipSampler::new(&data.clips, 3).indices(data.len()).collect::<Vec<_>>(),
        [0, 0, 1]
    );
    assert_eq!(RandomClipSampler::new(&data.clips, 1).with_seed(1).indices(data.len()).count(), 1);
    let annotation = root.path().join("kinetics.csv");
    fs::write(&annotation, "label,youtube_id,time_start,time_end\nplaying,one,0,10\n")?;
    let flat = root.path().join("flat");
    fs::create_dir(&flat)?;
    fs::copy(&video, flat.join("one_000000_000010.mp4"))?;
    assert_eq!(VideoDataset::kinetics_from_annotations(&flat, &annotation, options)?.len(), 2);

    let annotations = root.path().join("annotations");
    fs::create_dir(&annotations)?;
    fs::write(annotations.join("trainlist01.txt"), "playing/one.avi 1\n")?;
    fs::write(annotations.join("playing_test_split1.txt"), "one.avi 2\n")?;
    assert_eq!(
        VideoDataset::ucf101(root.path().join("train"), &annotations, 1, true, options)?.len(),
        2
    );
    assert_eq!(
        VideoDataset::hmdb51(root.path().join("train"), &annotations, 1, false, options)?.len(),
        2
    );
    Ok(())
}
