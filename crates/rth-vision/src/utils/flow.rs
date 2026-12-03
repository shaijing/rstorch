use rth::{Kind, Result, Tensor};

use super::invalid;

/// Colorizes float32 optical flow `[2, H, W]` or `[N, 2, H, W]` using the
/// Middlebury color wheel. Magnitudes are normalized across the whole batch.
pub fn flow_to_image(flow: &Tensor) -> Result<Tensor> {
    let _guard = rth::no_grad_guard();
    if flow.f_kind()? != Kind::Float {
        return Err(invalid("flow_to_image expects float32 flow"));
    }
    let single = flow.dim() == 3;
    let flow = if single { flow.f_unsqueeze(0)? } else { flow.shallow_clone() };
    let (batch, channels, h, w) = flow.size4()?;
    if channels != 2 {
        return Err(invalid("flow_to_image expects channels for horizontal and vertical flow"));
    }
    if flow.numel() == 0 {
        let output = Tensor::f_zeros([batch, 3, h, w], (Kind::Uint8, flow.device()))?;
        return if single { output.f_squeeze_dim(0) } else { Ok(output) };
    }
    if flow.f_isfinite()?.f_all()?.int64_value(&[]) == 0 {
        return Err(invalid("flow_to_image requires finite displacements"));
    }
    let norm = |t: &Tensor| {
        t.f_square()?.f_sum_dim_intlist([1i64].as_slice(), false, Kind::Float)?.f_sqrt()
    };
    let maximum = norm(&flow)?.f_max()?;
    let normal = flow.f_div(&maximum.f_add_scalar(f32::EPSILON as f64)?)?;
    let magnitude = norm(&normal)?.f_unsqueeze(-1)?;
    let x = normal.f_select(1, 0)?.f_neg()?;
    let y = normal.f_select(1, 1)?.f_neg()?;
    let wheel = Tensor::f_from_slice(&color_wheel())?
        .f_view([-1, 3])?
        .f_to_device(flow.device())?
        .f_div_scalar(255.0)?;
    let size = wheel.size()[0];
    let position = y
        .f_atan2(&x)?
        .f_div_scalar(std::f64::consts::PI)?
        .f_add_scalar(1.0)?
        .f_div_scalar(2.0)?
        .f_mul_scalar(size - 1)?;
    let first = position.f_floor()?.f_to_kind(Kind::Int64)?;
    let second = first.f_add_scalar(1)?.f_remainder(size)?;
    let blend = position.f_sub(&first.f_to_kind(Kind::Float)?)?.f_unsqueeze(-1)?;
    let gather = |indices: &Tensor| {
        wheel.f_index_select(0, &indices.f_reshape([-1])?)?.f_view([batch, h, w, 3])
    };
    let color = gather(&first)?
        .f_mul(&blend.f_rsub_scalar(1.0)?)?
        .f_add(&gather(&second)?.f_mul(&blend)?)?;
    let output = magnitude
        .f_mul(&color.f_rsub_scalar(1.0)?)?
        .f_rsub_scalar(1.0)?
        .f_mul_scalar(255.0)?
        .f_floor()?
        .f_to_kind(Kind::Uint8)?
        .f_permute([0, 3, 1, 2])?;
    if single {
        output.f_squeeze_dim(0)
    } else {
        Ok(output)
    }
}

fn color_wheel() -> Vec<f32> {
    let segments = [
        (15, [255, 0, 0], [255, 255, 0]),
        (6, [255, 255, 0], [0, 255, 0]),
        (4, [0, 255, 0], [0, 255, 255]),
        (11, [0, 255, 255], [0, 0, 255]),
        (13, [0, 0, 255], [255, 0, 255]),
        (6, [255, 0, 255], [255, 0, 0]),
    ];
    let mut colors = Vec::with_capacity(55 * 3);
    for (steps, from, to) in segments {
        for i in 0..steps {
            for (a, b) in from.into_iter().zip(to) {
                colors.push((a + (b - a) * i / steps) as f32);
            }
        }
    }
    colors
}
