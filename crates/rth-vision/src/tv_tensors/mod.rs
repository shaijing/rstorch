//! Tensor wrappers for spatial and temporal data used by vision transforms.

mod boxes;
mod sample;

pub(crate) use boxes::fit_rectangle;
pub use boxes::{BoundingBoxes, BoxFormat, ClampingMode};
pub use sample::Sample;

use rth::{Kind, Result, RthError, Tensor};

pub(crate) fn invalid(message: &str) -> RthError {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message).into()
}

pub(crate) fn validate_canvas(canvas: [i64; 2]) -> Result<()> {
    if canvas.iter().any(|&value| value <= 0) {
        return Err(invalid("canvas height and width must be positive"));
    }
    Ok(())
}

fn spatial_size(tensor: &Tensor, min_rank: usize) -> Result<[i64; 2]> {
    let shape = tensor.size();
    match shape.as_slice() {
        [.., height, width] if shape.len() >= min_rank => {
            let canvas = [*height, *width];
            validate_canvas(canvas)?;
            Ok(canvas)
        }
        _ => Err(invalid("tensor has too few dimensions for its spatial type")),
    }
}

macro_rules! spatial_tensor {
    ($(#[$doc:meta])* $name:ident, $rank:literal, $check:expr) => {
        $(#[$doc])*
        #[derive(Debug)]
        pub struct $name {
            tensor: Tensor,
            canvas: [i64; 2],
        }

        impl $name {
            pub fn new(tensor: Tensor) -> Result<Self> {
                let canvas = spatial_size(&tensor, $rank)?;
                if !$check(&tensor.size()) {
                    return Err(invalid("image channels or video frames must be nonempty"));
                }
                Ok(Self { tensor, canvas })
            }

            pub fn tensor(&self) -> &Tensor {
                &self.tensor
            }

            pub fn into_tensor(self) -> Tensor {
                self.tensor
            }

            /// Spatial size in height, width order.
            pub fn canvas_size(&self) -> [i64; 2] {
                self.canvas
            }

            pub fn shallow_clone(&self) -> Self {
                Self { tensor: self.tensor.shallow_clone(), canvas: self.canvas }
            }
        }
    };
}

/// An image tensor of shape `[..., C, H, W]`.
#[derive(Debug)]
pub struct Image {
    tensor: Tensor,
    canvas: [i64; 2],
    unsigned16: bool,
}

impl Image {
    pub fn new(tensor: Tensor) -> Result<Self> {
        let canvas = spatial_size(&tensor, 3)?;
        let shape = tensor.size();
        if shape[shape.len() - 3] <= 0 {
            return Err(invalid("image channels must be nonempty"));
        }
        Ok(Self { tensor, canvas, unsigned16: false })
    }

    /// Wraps an Int32 image carrying unsigned 16-bit samples in the range 0–65535.
    pub fn from_unsigned16(tensor: Tensor) -> Result<Self> {
        if tensor.f_kind()? != Kind::Int {
            return Err(invalid("unsigned 16-bit image samples require Int32 storage"));
        }
        let mut image = Self::new(tensor)?;
        image.unsigned16 = true;
        Ok(image)
    }

    /// Indicates that these Int32 values represent unsigned 16-bit samples.
    pub fn is_unsigned_16bit(&self) -> bool {
        self.unsigned16
    }

    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub fn into_tensor(self) -> Tensor {
        self.tensor
    }

    /// Spatial size in height, width order.
    pub fn canvas_size(&self) -> [i64; 2] {
        self.canvas
    }

    pub fn shallow_clone(&self) -> Self {
        Self {
            tensor: self.tensor.shallow_clone(),
            canvas: self.canvas,
            unsigned16: self.unsigned16,
        }
    }

    pub(crate) fn with_tensor(&self, tensor: Tensor) -> Result<Self> {
        let mut image = Self::new(tensor)?;
        image.unsigned16 = self.unsigned16 && image.tensor.f_kind()? == Kind::Int;
        Ok(image)
    }
}

spatial_tensor!(
    /// A video tensor of shape `[..., T, C, H, W]`.
    Video,
    4,
    |shape: &[i64]| shape[shape.len() - 4..shape.len() - 2].iter().all(|&size| size > 0)
);
spatial_tensor!(
    /// A categorical or boolean spatial mask of shape `[..., H, W]`.
    Mask,
    2,
    |_: &[i64]| true
);

pub(crate) fn coordinate_kind(tensor: &Tensor) -> Result<Kind> {
    match tensor.f_kind()? {
        Kind::Half | Kind::BFloat16 | Kind::Float => Ok(Kind::Float),
        Kind::Uint8 | Kind::Int8 | Kind::Int16 | Kind::Int | Kind::Int64 | Kind::Double => {
            Ok(Kind::Double)
        }
        _ => Err(invalid("expected real coordinates")),
    }
}

#[derive(Debug)]
pub struct KeyPoints {
    tensor: Tensor,
    canvas: [i64; 2],
}

impl KeyPoints {
    /// Coordinates are `[x, y]` in a tensor of shape `[N, ..., 2]`.
    pub fn new(tensor: Tensor, canvas_size: [i64; 2]) -> Result<Self> {
        validate_canvas(canvas_size)?;
        coordinate_kind(&tensor)?;
        if !matches!(tensor.size().as_slice(), [_, .., 2]) {
            return Err(invalid("keypoints require shape [N, ..., 2]"));
        }
        Ok(Self { tensor, canvas: canvas_size })
    }

    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub fn into_tensor(self) -> Tensor {
        self.tensor
    }

    pub fn canvas_size(&self) -> [i64; 2] {
        self.canvas
    }

    pub fn shallow_clone(&self) -> Self {
        Self { tensor: self.tensor.shallow_clone(), canvas: self.canvas }
    }

    pub fn clamp(&self) -> Result<Self> {
        let [h, w] = self.canvas;
        let x = self.tensor.f_select(-1, 0)?.f_clamp(0, w - 1)?;
        let y = self.tensor.f_select(-1, 1)?.f_clamp(0, h - 1)?;
        Self::new(Tensor::f_stack(&[x, y], -1)?, self.canvas)
    }

    /// One validity value per point or group of points.
    pub fn valid_mask(&self) -> Result<Tensor> {
        let [h, w] = self.canvas;
        let shape = self.tensor.size();
        let n = shape[0];
        let group = shape[1..shape.len() - 1].iter().product::<i64>();
        let x = self.tensor.f_select(-1, 0)?.f_reshape([n, group])?;
        let y = self.tensor.f_select(-1, 1)?.f_reshape([n, group])?;
        x.f_ge(0)?
            .f_logical_and(&x.f_lt(w)?)?
            .f_logical_and(&y.f_ge(0)?)?
            .f_logical_and(&y.f_lt(h)?)?
            .f_all_dim(1, false)
    }

    pub fn sanitize(&self) -> Result<(Self, Tensor)> {
        let valid = self.valid_mask()?;
        let kept = self.select(&valid.f_nonzero()?.f_squeeze_dim(1)?)?;
        Ok((kept, valid))
    }

    pub(crate) fn select(&self, indices: &Tensor) -> Result<Self> {
        Self::new(select_rows(&self.tensor, indices)?, self.canvas)
    }
}

pub(crate) fn select_rows(tensor: &Tensor, indices: &Tensor) -> Result<Tensor> {
    tensor.f_index_select(0, &indices.f_to_device(tensor.device())?)
}
