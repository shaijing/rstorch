//! Joint geometry for an image, boxes, keypoints and masks.

mod datasets;

pub use datasets::{
    cityscapes_instance_sample, cityscapes_semantic_sample, coco_sample, kitti_sample,
    oxford_trimap_sample, segmentation_sample, voc_sample, wider_face_sample,
};

use rth::{Kind, Result, Tensor};

use crate::transforms::functional as f;
use crate::transforms::functional::{Affine, InterpolationMode, PaddingMode, Size};
use crate::transforms::ImageClone;
use crate::tv_tensors::{
    coordinate_kind, invalid, BoundingBoxes, ClampingMode, Image, KeyPoints, Mask, Sample, Video,
};

macro_rules! image_clone {
    ($($ty:ty),+ $(,)?) => {
        $(impl ImageClone for $ty {
            fn clone_image(&self) -> Self {
                self.shallow_clone()
            }
        })+
    };
}

image_clone!(Sample, Image, Mask, BoundingBoxes, KeyPoints, Video);

#[derive(Clone, Copy)]
enum Points {
    Box,
    KeyPoint,
}

#[derive(Clone, Copy)]
enum BoxGeometry {
    Flip,
    Clip,
    Resize,
    Refit,
}

impl Sample {
    pub fn resize(&self, size: Size, mode: InterpolationMode, antialias: bool) -> Result<Self> {
        let image =
            self.image.with_tensor(f::resize_v2(self.image.tensor(), size, mode, antialias)?)?;
        let [h, w] = self.canvas_size();
        let [oh, ow] = image.canvas_size();
        let scale = [ow as f64 / w as f64, oh as f64 / h as f64];
        self.geometry(
            image,
            |m| nearest_resize(m, [oh, ow]),
            |p, _| p.f_mul(&constant_like(&scale, p)?),
            BoxGeometry::Resize,
        )
    }

    pub fn crop(&self, top: i64, left: i64, height: i64, width: i64) -> Result<Self> {
        let crop = |img: &Tensor| f::crop(img, top, left, height, width);
        let image = self.image.with_tensor(crop(self.image.tensor())?)?;
        self.geometry(
            image,
            crop,
            |p, _| p.f_sub(&constant_like(&[left as f64, top as f64], p)?),
            BoxGeometry::Clip,
        )
    }

    pub fn center_crop(&self, height: i64, width: i64) -> Result<Self> {
        if height <= 0 || width <= 0 {
            return Err(invalid("crop dimensions must be positive"));
        }
        let [h, w] = self.canvas_size();
        self.crop(f::center_offset(h, height), f::center_offset(w, width), height, width)
    }

    pub fn pad(&self, padding: [i64; 4], mode: PaddingMode) -> Result<Self> {
        self.pad_with_mask_fill(padding, mode, 0.0)
    }

    /// Pads image and masks using independent fill values in constant mode.
    /// Other padding modes copy the edge or reflected pixels on both inputs.
    pub fn pad_with_mask_fill(
        &self,
        padding: [i64; 4],
        mode: PaddingMode,
        mask_fill: f64,
    ) -> Result<Self> {
        let image = self.image.with_tensor(f::pad(self.image.tensor(), padding, mode)?)?;
        let mask_mode = match mode {
            PaddingMode::Constant(_) => PaddingMode::Constant(mask_fill),
            mode => mode,
        };
        self.geometry(
            image,
            |m| f::pad(m, padding, mask_mode),
            |p, _| p.f_add(&constant_like(&[padding[0] as f64, padding[1] as f64], p)?),
            BoxGeometry::Clip,
        )
    }

    pub fn horizontal_flip(&self) -> Result<Self> {
        self.flip(0, -1)
    }

    pub fn vertical_flip(&self) -> Result<Self> {
        self.flip(1, -2)
    }

    fn flip(&self, axis: usize, dim: i64) -> Result<Self> {
        let flip = |img: &Tensor| img.f_flip([dim]);
        let image = self.image.with_tensor(flip(self.image.tensor())?)?;
        let extent = self.canvas_size()[1 - axis];
        self.geometry(
            image,
            flip,
            |points, kind| {
                let mut offset = [0.0; 2];
                offset[axis] = (extent - i64::from(matches!(kind, Points::KeyPoint))) as f64;
                let mut scale = [1.0; 2];
                scale[axis] = -1.0;
                points
                    .f_mul(&constant_like(&scale, points)?)?
                    .f_add(&constant_like(&offset, points)?)
            },
            BoxGeometry::Flip,
        )
    }

    pub fn affine(
        &self,
        params: Affine,
        mode: InterpolationMode,
        fill: Option<&[f64]>,
    ) -> Result<Self> {
        let [h, w] = self.canvas_size();
        self.affine_matrix(f::inverse_matrix(params, h, w)?, [h, w], mode, fill)
    }

    pub fn rotate(
        &self,
        angle: f64,
        mode: InterpolationMode,
        expand: bool,
        center: Option<[f64; 2]>,
        fill: Option<&[f64]>,
    ) -> Result<Self> {
        let (matrix, output) = f::rotation_parameters(angle, expand, center, self.canvas_size())?;
        self.affine_matrix(matrix, output, mode, fill)
    }

    fn affine_matrix(
        &self,
        matrix: [[f64; 3]; 2],
        output: [i64; 2],
        mode: InterpolationMode,
        fill: Option<&[f64]>,
    ) -> Result<Self> {
        let image =
            self.image.with_tensor(f::warp(self.image.tensor(), matrix, output, mode, fill)?)?;
        let [[a, b, x], [c, d, y]] = matrix;
        let det = a * d - b * c;
        if !det.is_finite() || det == 0.0 {
            return Err(invalid("singular affine matrix"));
        }
        let forward = [d / det, -c / det, -b / det, a / det];
        let [h, w] = self.canvas_size();
        let [oh, ow] = image.canvas_size();
        let offset = [w as f64 / 2.0 + x, h as f64 / 2.0 + y];
        let center = [ow as f64 / 2.0, oh as f64 / 2.0];
        self.geometry(
            image,
            |m| f::warp(m, matrix, output, InterpolationMode::Nearest, None),
            |points, _| {
                points
                    .f_sub(&constant_like(&offset, points)?)?
                    .f_matmul(&constant_like(&forward, points)?.f_reshape([2, 2])?)?
                    .f_add(&constant_like(&center, points)?)
            },
            BoxGeometry::Refit,
        )
    }

    pub fn perspective(
        &self,
        start: [[f64; 2]; 4],
        end: [[f64; 2]; 4],
        mode: InterpolationMode,
        fill: Option<&[f64]>,
    ) -> Result<Self> {
        let coefficients = f::perspective_coefficients(start, end)?;
        let canvas = self.canvas_size();
        let image = self.image.with_tensor(f::perspective_warp(
            self.image.tensor(),
            coefficients,
            canvas,
            mode,
            fill,
        )?)?;
        let [a, b, c, d, e, f, g, h] = coefficients.map(f64::from);
        let inverse = Tensor::f_linalg_inv(
            &Tensor::f_from_slice(&[a, d, g, b, e, h, c, f, 1.0])?.f_reshape([3, 3])?,
        )?;
        self.geometry(
            image,
            |m| f::perspective_warp(m, coefficients, canvas, InterpolationMode::Nearest, None),
            |points, _| {
                let shape = points.size();
                let flat = points.f_reshape([-1, 2])?;
                let ones = flat.f_narrow(-1, 0, 1)?.f_ones_like()?;
                let coords = Tensor::f_cat(&[flat, ones], -1)?.f_matmul(
                    &inverse.f_to_device(points.device())?.f_to_kind(points.f_kind()?)?,
                )?;
                coords.f_narrow(-1, 0, 2)?.f_div(&coords.f_narrow(-1, 2, 1)?)?.f_reshape(shape)
            },
            BoxGeometry::Refit,
        )
    }

    pub fn elastic_transform(
        &self,
        displacement: &Tensor,
        mode: InterpolationMode,
        fill: Option<&[f64]>,
    ) -> Result<Self> {
        use super::random_geometry::elastic_transform;

        let image = self.image.with_tensor(elastic_transform(
            self.image.tensor(),
            displacement,
            mode,
            fill,
        )?)?;
        let [h, w] = self.canvas_size();
        self.geometry(
            image,
            |m| elastic_transform(m, displacement, InterpolationMode::Nearest, None),
            // Approximate the inverse sampling grid as identity minus displacement.
            |points, _| {
                let shape = points.size();
                let flat = points.f_reshape([-1, 2])?;
                let sites = flat.f_ceil()?.f_to_kind(Kind::Int64)?;
                let x = sites.f_select(-1, 0)?.f_clamp(0, w - 1)?;
                let y = sites.f_select(-1, 1)?.f_clamp(0, h - 1)?;
                let index = y.f_mul_scalar(w)?.f_add(&x)?.f_to_device(displacement.device())?;
                let delta = displacement
                    .f_reshape([-1, 2])?
                    .f_index_select(0, &index)?
                    .f_to_device(points.device())?
                    .f_to_kind(points.f_kind()?)?;
                let scale = constant_like(&[w as f64 / 2.0, h as f64 / 2.0], points)?;
                Tensor::f_stack(&[x, y], -1)?
                    .f_to_kind(points.f_kind()?)?
                    .f_sub(&delta.f_mul(&scale)?)?
                    .f_reshape(shape)
            },
            BoxGeometry::Refit,
        )
    }

    pub fn clamp_boxes(&self, mode: ClampingMode) -> Result<Self> {
        let boxes = self
            .boxes
            .as_ref()
            .map(|boxes| boxes.shallow_clone().with_clamping_mode(mode).clamp())
            .transpose()?;
        Ok(Self { boxes, ..self.shallow_clone() })
    }

    pub fn clamp_keypoints(&self) -> Result<Self> {
        let keypoints = self.keypoints.as_ref().map(KeyPoints::clamp).transpose()?;
        Ok(Self { keypoints, ..self.shallow_clone() })
    }

    fn geometry(
        &self,
        image: Image,
        mask_transform: impl Fn(&Tensor) -> Result<Tensor>,
        point_transform: impl Fn(&Tensor, Points) -> Result<Tensor>,
        geometry: BoxGeometry,
    ) -> Result<Self> {
        let canvas = image.canvas_size();
        let boxes = self
            .boxes
            .as_ref()
            .map(|boxes| {
                let mut corners = point_transform(&boxes.corners()?, Points::Box)?;
                match geometry {
                    BoxGeometry::Flip => {
                        if boxes.format().rotated() {
                            let indices = Tensor::f_from_slice(&[1i64, 0, 3, 2])?
                                .f_to_device(corners.device())?;
                            corners = corners.f_index_select(1, &indices)?;
                        }
                    }
                    BoxGeometry::Resize | BoxGeometry::Refit if boxes.format().rotated() => {
                        corners = crate::tv_tensors::fit_rectangle(&corners)?;
                    }
                    _ => {}
                }
                let clip = match geometry {
                    BoxGeometry::Flip => false,
                    BoxGeometry::Resize => boxes.format().rotated(),
                    _ => true,
                };
                boxes.transform_corners(&corners, canvas, clip)
            })
            .transpose()?;
        let keypoints = self
            .keypoints
            .as_ref()
            .map(|keypoints| {
                let tensor = keypoints.tensor();
                let points = point_transform(
                    &tensor.f_to_kind(coordinate_kind(tensor)?)?,
                    Points::KeyPoint,
                )?;
                KeyPoints::new(points.f_to_kind(tensor.f_kind()?)?, canvas)
            })
            .transpose()?;
        let mask_transform = |mask: &Mask| {
            let tensor = mask.tensor();
            let mut shape = tensor.size();
            let rank = shape.len();
            shape[rank - 2..].copy_from_slice(&canvas);
            if tensor.numel() == 0 {
                return Mask::new(Tensor::f_empty(shape, (tensor.f_kind()?, tensor.device()))?);
            }
            let data = tensor.f_unsqueeze(-3)?;
            Mask::new(mask_transform(&data)?.f_reshape(shape)?)
        };
        Ok(Self {
            image,
            boxes,
            keypoints,
            masks: self.masks.as_ref().map(&mask_transform).transpose()?,
            semantic_mask: self.semantic_mask.as_ref().map(mask_transform).transpose()?,
            visibility: self.visibility.as_ref().map(Tensor::shallow_clone),
            labels: self.labels.as_ref().map(Tensor::shallow_clone),
        })
    }
}

fn constant_like(values: &[f64], tensor: &Tensor) -> Result<Tensor> {
    Tensor::f_from_slice(values)?.f_to_device(tensor.device())?.f_to_kind(tensor.f_kind()?)
}

fn nearest_resize(mask: &Tensor, [height, width]: [i64; 2]) -> Result<Tensor> {
    let shape = mask.size();
    let [h, w] = [shape[shape.len() - 2], shape[shape.len() - 1]];
    let indices = |input, output| {
        Tensor::f_arange(output, (Kind::Int64, mask.device()))?
            .f_mul_scalar(input)?
            .f_floor_divide_scalar(output)
    };
    mask.f_index_select(-2, &indices(h, height)?)?.f_index_select(-1, &indices(w, width)?)
}
