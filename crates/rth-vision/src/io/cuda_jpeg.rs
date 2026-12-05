//! CUDA JPEG coding through a runtime-loaded NVIDIA nvJPEG library.
//!
//! Decode takes host byte tensors and returns CUDA CHW byte tensors. Encode
//! takes CUDA RGB images and returns CUDA byte tensors. Batch decode groups
//! images by output channel count and invokes nvJPEG's batched decoder. Batch
//! encode reuses encoder resources across images of the same device.
//!
//! nvJPEG 11.6 or later must be visible to the platform's dynamic loader.
//! EXIF orientation is handled by the CPU image API.

use std::{ffi::c_void, ptr, sync::OnceLock};

use libloading::Library;
use rth::{Cuda, CudaStream, Device, Kind, Result, RthError, Tensor};

use super::image::ImageReadMode;

type Handle = *mut c_void;
type Stream = *mut c_void;
type Destroy = unsafe extern "system" fn(Handle) -> i32;
const Y: i32 = 2;
const RGB: i32 = 3;
const CSS_444: i32 = 0;

#[repr(C)]
struct Image {
    channel: [*mut u8; 4],
    pitch: [usize; 4],
}

impl Image {
    fn planar(tensor: &Tensor, channels: usize, width: usize, height: usize) -> Self {
        let plane_size = width * height;
        let base = tensor.data_ptr().cast::<u8>();
        let mut descriptor = Self { channel: [ptr::null_mut(); 4], pitch: [0; 4] };
        for channel in 0..channels {
            descriptor.channel[channel] = base.wrapping_add(channel * plane_size);
            descriptor.pitch[channel] = width;
        }
        descriptor
    }
}

macro_rules! nvjpeg_api {
    ($($name:ident : $signature:ty),+ $(,)?) => {
        #[allow(non_snake_case)]
        struct Api {
            _library: Library,
            $($name: $signature),+
        }

        impl Api {
            #[allow(non_snake_case)]
            fn load() -> std::result::Result<Self, String> {
                let library = library()?;
                // Symbol types match the nvJPEG ABI, and Api retains the library.
                $(let $name = unsafe {
                    *library.get::<$signature>(concat!(stringify!($name), "\0").as_bytes())
                        .map_err(|error| format!("{}: {error}", stringify!($name)))?
                };)+
                Ok(Self { _library: library, $($name),+ })
            }
        }
    };
}

nvjpeg_api! {
    nvjpegGetProperty: unsafe extern "system" fn(i32, *mut i32) -> i32,
    nvjpegCreateSimple: unsafe extern "system" fn(*mut Handle) -> i32,
    nvjpegDestroy: Destroy,
    nvjpegJpegStateCreate: unsafe extern "system" fn(Handle, *mut Handle) -> i32,
    nvjpegJpegStateDestroy: Destroy,
    nvjpegGetImageInfo: unsafe extern "system" fn(Handle, *const u8, usize, *mut i32, *mut i32, *mut i32, *mut i32) -> i32,
    nvjpegDecodeBatchedInitialize: unsafe extern "system" fn(Handle, Handle, i32, i32, i32) -> i32,
    nvjpegDecodeBatched: unsafe extern "system" fn(Handle, Handle, *const *const u8, *const usize, *mut Image, Stream) -> i32,
    nvjpegEncoderStateCreate: unsafe extern "system" fn(Handle, *mut Handle, Stream) -> i32,
    nvjpegEncoderStateDestroy: Destroy,
    nvjpegEncoderParamsCreate: unsafe extern "system" fn(Handle, *mut Handle, Stream) -> i32,
    nvjpegEncoderParamsDestroy: Destroy,
    nvjpegEncoderParamsSetQuality: unsafe extern "system" fn(Handle, i32, Stream) -> i32,
    nvjpegEncoderParamsSetSamplingFactors: unsafe extern "system" fn(Handle, i32, Stream) -> i32,
    nvjpegEncodeImage: unsafe extern "system" fn(Handle, Handle, Handle, *const Image, i32, i32, i32, Stream) -> i32,
    nvjpegEncodeRetrieveBitstreamDevice: unsafe extern "system" fn(Handle, Handle, *mut u8, *mut usize, Stream) -> i32,
}

fn library() -> std::result::Result<Library, String> {
    let names: &[&str] = if cfg!(target_os = "linux") {
        &["libnvjpeg.so", "libnvjpeg.so.13", "libnvjpeg.so.12", "libnvjpeg.so.11"]
    } else if cfg!(target_os = "windows") {
        &["nvjpeg64_13.dll", "nvjpeg64_12.dll", "nvjpeg64_11.dll"]
    } else {
        return Err("nvJPEG is supported on Linux and Windows".into());
    };
    for name in names {
        // These are standard nvJPEG library names resolved by the system loader.
        if let Ok(library) = unsafe { Library::new(*name) } {
            return Ok(library);
        }
    }
    Err(format!("could not load nvJPEG (tried {})", names.join(", ")))
}

fn api() -> Result<&'static Api> {
    static API: OnceLock<std::result::Result<Api, String>> = OnceLock::new();
    API.get_or_init(|| {
        let api = Api::load()?;
        let version = |property| {
            let mut value = 0;
            let status = unsafe { (api.nvjpegGetProperty)(property, &mut value) };
            check(status, "read library version").map_err(|error| error.to_string())?;
            Ok::<_, String>(value)
        };
        let (major, minor) = (version(0)?, version(1)?);
        if (major, minor) < (11, 6) {
            return Err(format!("nvJPEG 11.6 or later is required, found {major}.{minor}"));
        }
        Ok(api)
    })
    .as_ref()
    .map_err(|error| RthError::Torch(error.clone()))
}

/// Whether CUDA and a compatible nvJPEG library are available at runtime.
pub fn is_available() -> bool {
    Cuda::is_available() && api().is_ok()
}

fn check(status: i32, operation: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let reason = match status {
        1 => "not initialized",
        2 => "invalid parameter",
        3 => "invalid JPEG",
        4 => "unsupported JPEG",
        5 => "allocation failure",
        6 => "execution failure",
        7 => "architecture mismatch",
        8 => "internal error",
        9 => "implementation unavailable",
        10 => "incomplete bitstream",
        _ => "unknown error",
    };
    Err(RthError::Torch(format!("nvJPEG {operation} failed: {reason} ({status})")))
}

struct Resource(Handle, Destroy);

impl Resource {
    fn create(
        make: impl FnOnce(*mut Handle) -> i32,
        destroy: Destroy,
        operation: &str,
    ) -> Result<Self> {
        let mut handle = ptr::null_mut();
        check(make(&mut handle), operation)?;
        if handle.is_null() {
            return Err(RthError::Torch(format!("nvJPEG {operation} returned a null handle")));
        }
        Ok(Self(handle, destroy))
    }
}

impl Drop for Resource {
    fn drop(&mut self) {
        unsafe { (self.1)(self.0) };
    }
}

fn codec(api: &Api) -> Result<Resource> {
    Resource::create(
        |handle| unsafe { (api.nvjpegCreateSimple)(handle) },
        api.nvjpegDestroy,
        "create codec",
    )
}

fn cuda_stream(device: usize) -> Result<CudaStream> {
    if !Cuda::is_available() || device >= Cuda::device_count() as usize {
        return Err(RthError::Torch(format!("CUDA device {device} is unavailable")));
    }
    CudaStream::current(device)
}

// Wait even when submission fails. The caller retains descriptors, inputs,
// outputs and nvJPEG state until work on their stream completes.
fn finish<T>(stream: &CudaStream, result: Result<T>) -> Result<T> {
    let waited = stream.synchronize();
    result.and_then(|value| waited.map(|_| value))
}

/// Decodes one CPU byte tensor into a CUDA image.
pub fn decode_jpeg(input: &Tensor, mode: ImageReadMode, device: usize) -> Result<Tensor> {
    decode_jpeg_batch(std::slice::from_ref(input), mode, device).map(|mut output| output.remove(0))
}

/// Decodes a nonempty batch of CPU byte tensors, preserving input order.
///
/// Supports unchanged grayscale/RGB, Gray and RGB. JPEG has no alpha channel.
pub fn decode_jpeg_batch(
    inputs: &[Tensor],
    mode: ImageReadMode,
    device: usize,
) -> Result<Vec<Tensor>> {
    if inputs.is_empty() {
        return Err(RthError::Shape("empty JPEG batch".into()));
    }
    if !matches!(mode, ImageReadMode::Unchanged | ImageReadMode::Gray | ImageReadMode::Rgb) {
        return Err(RthError::Kind("nvJPEG decode supports unchanged, Gray and RGB".into()));
    }
    let inputs = inputs
        .iter()
        .map(|input| {
            if input.device() != Device::Cpu
                || input.f_kind()? != Kind::Uint8
                || input.dim() != 1
                || input.numel() == 0
            {
                return Err(RthError::Shape(
                    "expected a nonempty CPU uint8 JPEG byte vector".into(),
                ));
            }
            input.f_contiguous()
        })
        .collect::<Result<Vec<_>>>()?;
    let stream = cuda_stream(device)?;
    let raw_stream = stream.raw_handle()?;
    let api = api()?;
    stream.with_current(|| {
        let codec = codec(api)?;
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut groups = [Vec::new(), Vec::new()];
        for (index, input) in inputs.iter().enumerate() {
            let mut components = 0;
            let mut subsampling = 0;
            let mut widths = [0; 4];
            let mut heights = [0; 4];
            check(
                unsafe {
                    (api.nvjpegGetImageInfo)(
                        codec.0,
                        input.data_ptr().cast(),
                        input.numel(),
                        &mut components,
                        &mut subsampling,
                        widths.as_mut_ptr(),
                        heights.as_mut_ptr(),
                    )
                },
                "read JPEG header",
            )?;
            if !matches!(components, 1 | 3) || widths[0] <= 0 || heights[0] <= 0 {
                return Err(RthError::FileFormat(
                    "nvJPEG decode requires grayscale or three-component JPEG".into(),
                ));
            }
            let channels = match mode {
                ImageReadMode::Gray => 1,
                ImageReadMode::Rgb => 3,
                _ => components,
            };
            let (width, height) = (i64::from(widths[0]), i64::from(heights[0]));
            outputs.push(Tensor::f_empty(
                [i64::from(channels), height, width],
                (Kind::Uint8, Device::Cuda(device)),
            )?);
            groups[usize::from(channels == 3)].push(index);
        }
        for (indices, channels, format) in
            [(groups[0].as_slice(), 1, Y), (groups[1].as_slice(), 3, RGB)]
        {
            if indices.is_empty() {
                continue;
            }
            let state = Resource::create(
                |state| unsafe { (api.nvjpegJpegStateCreate)(codec.0, state) },
                api.nvjpegJpegStateDestroy,
                "create decoder state",
            )?;
            let count = i32::try_from(indices.len())
                .map_err(|_| RthError::Shape("too many JPEGs in one batch".into()))?;
            check(
                unsafe { (api.nvjpegDecodeBatchedInitialize)(codec.0, state.0, count, 1, format) },
                "initialize batch decoding",
            )?;
            let pointers: Vec<*const u8> =
                indices.iter().map(|&i| inputs[i].data_ptr().cast_const().cast()).collect();
            let lengths: Vec<usize> = indices.iter().map(|&i| inputs[i].numel()).collect();
            let mut descriptors: Vec<Image> = indices
                .iter()
                .map(|&i| {
                    let size = outputs[i].size();
                    Image::planar(&outputs[i], channels, size[2] as usize, size[1] as usize)
                })
                .collect();
            let status = unsafe {
                (api.nvjpegDecodeBatched)(
                    codec.0,
                    state.0,
                    pointers.as_ptr(),
                    lengths.as_ptr(),
                    descriptors.as_mut_ptr(),
                    raw_stream,
                )
            };
            finish(&stream, check(status, "decode JPEG batch"))?;
        }
        Ok(outputs)
    })?
}

/// Encodes one CUDA RGB image into CUDA JPEG bytes.
pub fn encode_jpeg(input: &Tensor, quality: i64) -> Result<Tensor> {
    encode_jpeg_batch(std::slice::from_ref(input), quality).map(|mut output| output.remove(0))
}

/// Encodes nonempty CHW RGB byte tensors on the same CUDA device.
///
/// Only RGB encoding is supported, as in torchvision's CUDA JPEG path.
pub fn encode_jpeg_batch(inputs: &[Tensor], quality: i64) -> Result<Vec<Tensor>> {
    if !(1..=100).contains(&quality) {
        return Err(RthError::FileFormat("JPEG quality must be in 1..=100".into()));
    }
    let first = inputs.first().ok_or_else(|| RthError::Shape("empty JPEG batch".into()))?;
    let Device::Cuda(device) = first.device() else {
        return Err(RthError::Torch("nvJPEG encode requires CUDA input".into()));
    };
    for input in inputs {
        if input.device() != Device::Cuda(device)
            || input.f_kind()? != Kind::Uint8
            || !matches!(input.size().as_slice(), [3, h, w] if (1..=65535).contains(h) && (1..=65535).contains(w))
        {
            return Err(RthError::Shape(
                "expected uint8 CHW RGB images on the same CUDA device".into(),
            ));
        }
    }
    let stream = cuda_stream(device)?;
    let raw_stream = stream.raw_handle()?;
    let api = api()?;
    stream.with_current(|| {
        let codec = codec(api)?;
        let state = Resource::create(
            |state| unsafe { (api.nvjpegEncoderStateCreate)(codec.0, state, raw_stream) },
            api.nvjpegEncoderStateDestroy,
            "create encoder state",
        )?;
        let params = Resource::create(
            |params| unsafe { (api.nvjpegEncoderParamsCreate)(codec.0, params, raw_stream) },
            api.nvjpegEncoderParamsDestroy,
            "create encoder parameters",
        )?;
        finish(
            &stream,
            (|| {
                check(
                    unsafe {
                        (api.nvjpegEncoderParamsSetQuality)(params.0, quality as i32, raw_stream)
                    },
                    "set JPEG quality",
                )?;
                check(
                    unsafe {
                        (api.nvjpegEncoderParamsSetSamplingFactors)(params.0, CSS_444, raw_stream)
                    },
                    "set JPEG sampling",
                )
            })(),
        )?;
        let mut outputs = Vec::with_capacity(inputs.len());
        for input in inputs {
            let image = input.f_contiguous()?;
            let size = image.size();
            let (height, width) = (size[1] as i32, size[2] as i32);
            let source = Image::planar(&image, 3, width as usize, height as usize);
            let mut length = 0;
            finish(
                &stream,
                (|| {
                    check(
                        unsafe {
                            (api.nvjpegEncodeImage)(
                                codec.0, state.0, params.0, &source, RGB, width, height, raw_stream,
                            )
                        },
                        "encode JPEG",
                    )?;
                    check(
                        unsafe {
                            (api.nvjpegEncodeRetrieveBitstreamDevice)(
                                codec.0,
                                state.0,
                                ptr::null_mut(),
                                &mut length,
                                raw_stream,
                            )
                        },
                        "measure JPEG bitstream",
                    )
                })(),
            )?;
            if length == 0 || length > i64::MAX as usize {
                return Err(RthError::Shape("invalid encoded JPEG length".into()));
            }
            let output = Tensor::f_empty([length as i64], (Kind::Uint8, Device::Cuda(device)))?;
            let status = unsafe {
                (api.nvjpegEncodeRetrieveBitstreamDevice)(
                    codec.0,
                    state.0,
                    output.data_ptr().cast(),
                    &mut length,
                    raw_stream,
                )
            };
            finish(&stream, check(status, "retrieve JPEG bitstream"))?;
            outputs.push(output.f_narrow(0, 0, length as i64)?);
        }
        Ok(outputs)
    })?
}
