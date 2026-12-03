use super::invalid;
use crate::tv_tensors::{BoxFormat, Sample};
use rth::{Kind, Result, Tensor};

/// Resize, normalize and batch detection inputs.
#[derive(Clone, Debug)]
pub struct DetectionTransform {
    pub min_size: i64,
    pub max_size: i64,
    pub size_divisible: i64,
    pub mean: [f64; 3],
    pub std: [f64; 3],
    /// Optional fixed (height, width) overrides an aspect-preserving resize.
    pub fixed_size: Option<[i64; 2]>,
}

impl Default for DetectionTransform {
    fn default() -> Self {
        Self {
            min_size: 800,
            max_size: 1333,
            size_divisible: 32,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            fixed_size: None,
        }
    }
}

#[derive(Debug)]
pub struct ImageBatch {
    pub tensors: Tensor,
    pub sizes: Vec<[i64; 2]>,
    pub original_sizes: Vec<[i64; 2]>,
}

#[derive(Debug)]
pub(crate) struct Target {
    pub boxes: Tensor,
    pub labels: Tensor,
    pub masks: Option<Tensor>,
    pub keypoints: Option<Tensor>,
    pub visibility: Option<Tensor>,
}

impl DetectionTransform {
    pub fn forward(&self, images: &[Tensor]) -> Result<ImageBatch> {
        if images.is_empty()
            || self.min_size <= 0
            || self.max_size <= 0
            || self.size_divisible <= 0
            || self.std.iter().any(|s| !s.is_finite() || *s <= 0.)
            || self.mean.iter().any(|m| !m.is_finite())
            || self.fixed_size.is_some_and(|size| size.iter().any(|&v| v <= 0))
        {
            return Err(invalid("invalid detection transform or empty image batch"));
        }
        let mut outputs = Vec::with_capacity(images.len());
        let mut sizes = Vec::with_capacity(images.len());
        let mut original_sizes = Vec::with_capacity(images.len());
        for image in images {
            let [c, h, w]: [i64; 3] =
                image.size().try_into().map_err(|_| invalid("expected CHW image"))?;
            if c != 3
                || h <= 0
                || w <= 0
                || image.device() != images[0].device()
                || image.kind() != images[0].kind()
            {
                return Err(invalid(
                    "detection expects nonempty RGB images on a common device and dtype",
                ));
            }
            let input = match image.kind() {
                Kind::Uint8 => image.to_kind(Kind::Float) / 255.,
                Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16 => image.shallow_clone(),
                _ => return Err(invalid("detection expects float images or uint8")),
            };
            let input = crate::transforms::functional::normalize(&input, &self.mean, &self.std)?;
            let size = if let Some(size) = self.fixed_size {
                size
            } else {
                let scale = (self.min_size as f64 / h.min(w) as f64)
                    .min(self.max_size as f64 / h.max(w) as f64);
                [
                    (h as f64 * scale).floor().max(1.) as i64,
                    (w as f64 * scale).floor().max(1.) as i64,
                ]
            };
            outputs.push(
                input.unsqueeze(0).f_upsample_bilinear2d(size, false, None, None)?.squeeze_dim(0),
            );
            sizes.push(size);
            original_sizes.push([h, w]);
        }
        let bounded = |axis: usize| {
            sizes
                .iter()
                .map(|size| size[axis])
                .max()
                .unwrap()
                .checked_add(self.size_divisible - 1)
                .map(|v| v / self.size_divisible * self.size_divisible)
                .ok_or_else(|| invalid("padded frame extent overflows"))
        };
        let h = bounded(0)?;
        let w = bounded(1)?;
        let padded = outputs
            .iter()
            .zip(&sizes)
            .map(|(x, size)| x.f_constant_pad_nd([0, w - size[1], 0, h - size[0]]))
            .collect::<Result<Vec<_>>>()?;
        Ok(ImageBatch { tensors: Tensor::f_stack(&padded, 0)?, sizes, original_sizes })
    }

    pub(crate) fn samples(
        &self,
        samples: &[Sample],
        classes: i64,
    ) -> Result<(ImageBatch, Vec<Target>)> {
        self.samples_with_first_class(samples, classes, 1)
    }

    pub(crate) fn samples_with_first_class(
        &self,
        samples: &[Sample],
        classes: i64,
        first: i64,
    ) -> Result<(ImageBatch, Vec<Target>)> {
        let images: Vec<_> =
            samples.iter().map(|sample| sample.image().tensor().shallow_clone()).collect();
        let batch = self.forward(&images)?;
        let mut targets = Vec::with_capacity(samples.len());
        for ((sample, &size), &orig) in samples.iter().zip(&batch.sizes).zip(&batch.original_sizes)
        {
            let boxes = sample
                .boxes()
                .ok_or_else(|| invalid("missing detection target boxes"))?
                .convert(BoxFormat::Xyxy)?;
            let labels = sample.labels().ok_or_else(|| invalid("missing detection labels"))?;
            let labels = labels.to_device(batch.tensors.device());
            if labels.kind() != Kind::Int64
                || labels.dim() != 1
                || labels.size()[0] != boxes.tensor().size()[0]
                || (labels.numel() > 0
                    && (labels.min().int64_value(&[]) < first
                        || labels.max().int64_value(&[]) >= classes))
            {
                return Err(invalid(
                    "detection labels must be a non-background class-index vector",
                ));
            }
            let boxes =
                boxes.tensor().to_device(batch.tensors.device()).to_kind(batch.tensors.kind());
            if boxes.isfinite().all().int64_value(&[]) == 0
                || (boxes.narrow(1, 2, 2) - boxes.narrow(1, 0, 2)).le(0).any().int64_value(&[]) != 0
            {
                return Err(invalid(
                    "target boxes must be finite and have positive width and height",
                ));
            }
            let boxes = resize_boxes(&boxes, orig, size);
            let masks = sample.masks().map(|m| {
                m.tensor()
                    .to_device(batch.tensors.device())
                    .to_kind(batch.tensors.kind())
                    .unsqueeze(1)
                    .upsample_nearest2d(size, None, None)
                    .squeeze_dim(1)
            });
            let keypoints = sample.keypoints().map(|p| {
                let tensor =
                    p.tensor().to_device(batch.tensors.device()).to_kind(batch.tensors.kind());
                let ratio = Tensor::from_slice(&[
                    size[1] as f64 / orig[1] as f64,
                    size[0] as f64 / orig[0] as f64,
                ])
                .to_device(tensor.device())
                .to_kind(tensor.kind());
                tensor * ratio
            });
            let visibility = sample.visibility().map(|v| v.to_device(batch.tensors.device()));
            targets.push(Target { boxes, labels, masks, keypoints, visibility });
        }
        Ok((batch, targets))
    }
}

pub(crate) fn resize_boxes(
    boxes: &Tensor,
    [old_h, old_w]: [i64; 2],
    [new_h, new_w]: [i64; 2],
) -> Tensor {
    let w = new_w as f64 / old_w as f64;
    let h = new_h as f64 / old_h as f64;
    boxes * Tensor::from_slice(&[w, h, w, h]).to_device(boxes.device()).to_kind(boxes.kind())
}
