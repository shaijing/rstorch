#![cfg(feature = "cuda-jpeg")]

use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, ImageFormat};
use rth::{Cuda, CudaStream, Device, Kind, Result, Tensor};
use rth_vision::io::{
    cuda_jpeg,
    image::{ImageReadMode, encode_jpeg_batch},
};

#[test]
fn nvjpeg_coding_on_the_current_cuda_stream() -> Result<()> {
    if !Cuda::is_available() || !cuda_jpeg::is_available() {
        assert!(
            std::env::var_os("RTH_REQUIRE_CUDA_JPEG").is_none(),
            "CUDA and nvJPEG are required for this test run"
        );
        return Ok(());
    }
    let device = Device::Cuda(0);
    let stream = CudaStream::pooled(0, false)?;
    stream.with_current(|| {
        let make_rgb = |values: [u8; 3], width, height| -> Result<Tensor> {
            Tensor::f_from_slice(&values)?
                .f_to_device(device)?
                .f_view([3, 1, 1])?
                .f_expand([3, height, width], false)
        };
        let first = make_rgb([150, 80, 40], 21, 16)?;
        let second = make_rgb([30, 100, 220], 12, 21)?;
        assert!(!first.is_contiguous());
        let bytes = encode_jpeg_batch(&[first, second], 95)?;
        for stream in &bytes {
            assert_eq!(stream.device(), device);
            assert_eq!(stream.kind(), Kind::Uint8);
            let host = stream.f_to_device(Device::Cpu)?;
            let file = Vec::<u8>::try_from(host)?;
            assert_eq!(image::guess_format(&file).unwrap(), ImageFormat::Jpeg);
        }
        let mut inputs =
            bytes.into_iter().map(|t| t.f_to_device(Device::Cpu)).collect::<Result<Vec<_>>>()?;
        let mut gray = Vec::new();
        JpegEncoder::new_with_quality(&mut gray, 95)
            .encode(&[117; 8 * 9], 8, 9, ColorType::L8.into())
            .unwrap();
        inputs.insert(1, Tensor::f_from_slice(&gray)?);

        let restored = cuda_jpeg::decode_jpeg_batch(&inputs, ImageReadMode::Unchanged, 0)?;
        for (image, shape, rgb) in [
            (&restored[0], [3, 16, 21], &[150u8, 80, 40][..]),
            (&restored[1], [1, 9, 8], &[117][..]),
            (&restored[2], [3, 21, 12], &[30, 100, 220][..]),
        ] {
            assert_eq!(image.device(), device);
            assert_eq!(image.kind(), Kind::Uint8);
            assert_eq!(image.size(), shape);
            let target = Tensor::f_from_slice(rgb)?.f_to_device(device)?.f_view([-1, 1, 1])?;
            let max_error = image
                .f_to_kind(Kind::Float)?
                .f_sub(&target.f_to_kind(Kind::Float)?)?
                .f_abs()?
                .f_max()?
                .double_value(&[]);
            assert!(max_error <= 3.0, "GPU JPEG max pixel error: {max_error}");
        }
        assert_eq!(cuda_jpeg::decode_jpeg(&inputs[1], ImageReadMode::Rgb, 0)?.size(), [3, 9, 8]);
        assert_eq!(cuda_jpeg::decode_jpeg(&inputs[0], ImageReadMode::Gray, 0)?.size(), [1, 16, 21]);
        assert!(cuda_jpeg::decode_jpeg(&inputs[0], ImageReadMode::RgbAlpha, 0).is_err());
        assert!(cuda_jpeg::decode_jpeg_batch(&[], ImageReadMode::Rgb, 0).is_err());
        assert!(
            cuda_jpeg::decode_jpeg(&Tensor::f_from_slice(&[0_u8; 64])?, ImageReadMode::Rgb, 0)
                .is_err()
        );
        assert!(cuda_jpeg::encode_jpeg(&restored[1], 95).is_err());
        assert!(cuda_jpeg::encode_jpeg(&restored[0], 101).is_err());
        Ok(())
    })?
}
