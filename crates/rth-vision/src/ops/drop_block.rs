//! Spatial DropBlock regularization for feature maps.

use rth::{nn::ModuleT, Kind, Result, Tensor};

use super::{check_probability, invalid};

/// Drops contiguous blocks in `[N, C, H, W]` features.
pub fn drop_block2d(
    input: &Tensor,
    p: f64,
    block_size: i64,
    eps: f64,
    training: bool,
) -> Result<Tensor> {
    drop_block(input, p, block_size, eps, training, 2)
}

/// Drops contiguous blocks in `[N, C, D, H, W]` features.
pub fn drop_block3d(
    input: &Tensor,
    p: f64,
    block_size: i64,
    eps: f64,
    training: bool,
) -> Result<Tensor> {
    drop_block(input, p, block_size, eps, training, 3)
}

/// In-place variant of [drop_block2d].
pub fn drop_block2d_(
    input: &mut Tensor,
    p: f64,
    block_size: i64,
    eps: f64,
    training: bool,
) -> Result<()> {
    if let Some(mask) = drop_mask(input, p, block_size, eps, training, 2)? {
        let _ = input.f_mul_(&mask)?;
    }
    Ok(())
}

/// In-place variant of [drop_block3d].
pub fn drop_block3d_(
    input: &mut Tensor,
    p: f64,
    block_size: i64,
    eps: f64,
    training: bool,
) -> Result<()> {
    if let Some(mask) = drop_mask(input, p, block_size, eps, training, 3)? {
        let _ = input.f_mul_(&mask)?;
    }
    Ok(())
}

fn drop_block(
    input: &Tensor,
    p: f64,
    block_size: i64,
    eps: f64,
    training: bool,
    spatial_rank: usize,
) -> Result<Tensor> {
    match drop_mask(input, p, block_size, eps, training, spatial_rank)? {
        Some(mask) => input.f_mul(&mask),
        None => Ok(input.shallow_clone()),
    }
}

fn drop_mask(
    input: &Tensor,
    p: f64,
    block_size: i64,
    eps: f64,
    training: bool,
    spatial_rank: usize,
) -> Result<Option<Tensor>> {
    check_probability(p)?;
    let input_shape = input.size();
    if input_shape.len() != spatial_rank + 2 {
        return Err(invalid(format!("DropBlock requires an input of rank {}", spatial_rank + 2)));
    }
    if block_size <= 0 || !eps.is_finite() || eps <= 0.0 {
        return Err(invalid("DropBlock block_size and eps must be positive"));
    }
    if !training || p == 0.0 || input.numel() == 0 {
        return Ok(None);
    }
    if !input.f_is_floating_point()? {
        return Err(invalid("DropBlock requires floating-point features"));
    }
    let spatial = &input_shape[2..];
    let block = block_size.min(*spatial.iter().min().unwrap());
    if block % 2 == 0 {
        return Err(invalid("the effective DropBlock size must be odd"));
    }
    let mut centers = input_shape[..2].to_vec();
    centers.extend(spatial.iter().map(|&extent| extent - block + 1));
    let ratio = spatial
        .iter()
        .zip(&centers[2..])
        .fold(p, |p, (&extent, &count)| p * extent as f64 / (block as f64 * count as f64));
    let kind = input.f_kind()?;
    let mut noise = Tensor::f_empty(centers, (kind, input.device()))?;
    let noise = noise.f_bernoulli_float_(ratio.clamp(0.0, 1.0))?;
    let pad = block / 2;
    let noise = noise.f_constant_pad_nd(vec![pad; 2 * spatial_rank])?;
    let mask = if spatial_rank == 2 {
        noise.f_max_pool2d([block; 2], [1; 2], [pad; 2], [1; 2], false)?
    } else {
        noise.f_max_pool3d([block; 3], [1; 3], [pad; 3], [1; 3], false)?
    }
    .f_rsub_scalar(1.0)?;
    // Accumulate in Float for low precision inputs to keep large mask sums
    // and the all-dropped case representable.
    let accumulate = if kind == Kind::Double { kind } else { Kind::Float };
    let scale = mask
        .f_sum(accumulate)?
        .f_add_scalar(eps)?
        // When no feature survives, the mask is zero and the scale is immaterial.
        .f_clamp_min(1.0)?
        .f_reciprocal()?
        .f_mul_scalar(mask.numel() as f64)?;
    Ok(Some(mask.f_to_kind(accumulate)?.f_mul(&scale)?.f_to_kind(kind)?))
}

macro_rules! drop_block_module {
    ($name:ident, $function:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Debug)]
        pub struct $name {
            pub p: f64,
            pub block_size: i64,
            pub eps: f64,
        }

        impl $name {
            pub fn new(p: f64, block_size: i64) -> Result<Self> {
                check_probability(p)?;
                if block_size <= 0 {
                    return Err(invalid("DropBlock block_size must be positive"));
                }
                Ok(Self { p, block_size, eps: 1e-6 })
            }
        }

        impl ModuleT for $name {
            fn forward_t(&self, input: &Tensor, training: bool) -> Tensor {
                $function(input, self.p, self.block_size, self.eps, training).expect("DropBlock")
            }
        }
    };
}

drop_block_module!(DropBlock2d, drop_block2d, "DropBlock for NCHW feature maps.");
drop_block_module!(DropBlock3d, drop_block3d, "DropBlock for NCDHW feature maps.");
