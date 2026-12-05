//! Image and video input and output.

#[cfg(feature = "cuda-jpeg")]
pub mod cuda_jpeg;
pub mod image;
pub mod video;

pub use image::{
    GifAnimation, ImageReadMode, decode_avif, decode_gif, decode_gif_animation, decode_heic,
    decode_image, decode_image_bytes, decode_jpeg, decode_jpeg_batch, decode_jpeg_batch_on_device,
    decode_jpeg_on_device, decode_png, decode_webp, encode_jpeg, encode_jpeg_batch, encode_png,
    encode_png_batch, read_file, read_image, write_file, write_jpeg, write_png,
};
pub use video::{
    AudioMetadata, DecodedVideo, TimeBase, VideoLayout, VideoMetadata, VideoReadOptions,
    VideoReader, VideoTimestamp, read_video, read_video_timestamps,
};
