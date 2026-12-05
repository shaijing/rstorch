use rth::{Kind, Result, Tensor};

use super::{BoundingBoxes, Image, KeyPoints, Mask, invalid, select_rows};

/// An image and its spatial annotations.
///
/// Boxes, keypoint groups, instance masks, labels and optional visibility all
/// share their leading instance dimension. A semantic mask describes the full
/// canvas and is independent of that dimension.
#[derive(Debug)]
pub struct Sample {
    pub(crate) image: Image,
    pub(crate) boxes: Option<BoundingBoxes>,
    pub(crate) masks: Option<Mask>,
    pub(crate) semantic_mask: Option<Mask>,
    pub(crate) keypoints: Option<KeyPoints>,
    pub(crate) visibility: Option<Tensor>,
    pub(crate) labels: Option<Tensor>,
}

impl Sample {
    pub fn new(image: Image) -> Self {
        Self {
            image,
            boxes: None,
            masks: None,
            semantic_mask: None,
            keypoints: None,
            visibility: None,
            labels: None,
        }
    }

    pub fn image(&self) -> &Image {
        &self.image
    }
    pub fn boxes(&self) -> Option<&BoundingBoxes> {
        self.boxes.as_ref()
    }
    pub fn masks(&self) -> Option<&Mask> {
        self.masks.as_ref()
    }
    pub fn semantic_mask(&self) -> Option<&Mask> {
        self.semantic_mask.as_ref()
    }
    pub fn keypoints(&self) -> Option<&KeyPoints> {
        self.keypoints.as_ref()
    }
    pub fn visibility(&self) -> Option<&Tensor> {
        self.visibility.as_ref()
    }
    pub fn labels(&self) -> Option<&Tensor> {
        self.labels.as_ref()
    }

    pub fn canvas_size(&self) -> [i64; 2] {
        self.image.canvas_size()
    }

    pub fn shallow_clone(&self) -> Self {
        Self {
            image: self.image.shallow_clone(),
            boxes: self.boxes.as_ref().map(BoundingBoxes::shallow_clone),
            masks: self.masks.as_ref().map(Mask::shallow_clone),
            semantic_mask: self.semantic_mask.as_ref().map(Mask::shallow_clone),
            keypoints: self.keypoints.as_ref().map(KeyPoints::shallow_clone),
            visibility: self.visibility.as_ref().map(Tensor::shallow_clone),
            labels: self.labels.as_ref().map(Tensor::shallow_clone),
        }
    }

    pub fn with_boxes(mut self, boxes: BoundingBoxes) -> Result<Self> {
        self.check_canvas(boxes.canvas_size())?;
        self.boxes = Some(boxes);
        self.validate_instances()?;
        Ok(self)
    }

    /// Adds one categorical mask per instance in shape `[N, H, W]`.
    pub fn with_masks(mut self, masks: Mask) -> Result<Self> {
        self.check_canvas(masks.canvas_size())?;
        if masks.tensor().size().len() != 3 {
            return Err(invalid("instance masks require shape [N, H, W]"));
        }
        self.masks = Some(masks);
        self.validate_instances()?;
        Ok(self)
    }

    pub fn with_semantic_mask(mut self, mask: Mask) -> Result<Self> {
        self.check_canvas(mask.canvas_size())?;
        self.semantic_mask = Some(mask);
        Ok(self)
    }

    pub fn with_keypoints(mut self, points: KeyPoints) -> Result<Self> {
        self.check_canvas(points.canvas_size())?;
        self.keypoints = Some(points);
        self.validate_instances()?;
        Ok(self)
    }

    /// Adds a tensor with the same shape as the keypoints before their final XY axis.
    pub fn with_visibility(mut self, visibility: Tensor) -> Result<Self> {
        self.visibility = Some(visibility);
        self.validate_instances()?;
        Ok(self)
    }

    pub fn with_labels(mut self, labels: Tensor) -> Result<Self> {
        if labels.size().is_empty() {
            return Err(invalid("labels must have a leading instance dimension"));
        }
        self.labels = Some(labels);
        self.validate_instances()?;
        Ok(self)
    }

    /// Applies a photometric or dtype transform without moving annotations.
    pub fn map_image(&self, transform: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Self> {
        let image = self.image.with_tensor(transform(self.image.tensor())?)?;
        self.check_canvas(image.canvas_size())?;
        Ok(Self { image, ..self.shallow_clone() })
    }

    /// Keeps the indexed instances and all their associated annotations.
    pub fn select_instances(&self, indices: &Tensor) -> Result<Self> {
        if indices.f_kind()? != Kind::Int64 || indices.size().len() != 1 {
            return Err(invalid("instance indices must be an int64 vector"));
        }
        let select = |tensor: &Tensor| select_rows(tensor, indices);
        Ok(Self {
            image: self.image.shallow_clone(),
            boxes: self.boxes.as_ref().map(|boxes| boxes.select(indices)).transpose()?,
            masks: self
                .masks
                .as_ref()
                .map(|mask| select(mask.tensor()).and_then(Mask::new))
                .transpose()?,
            semantic_mask: self.semantic_mask.as_ref().map(Mask::shallow_clone),
            keypoints: self.keypoints.as_ref().map(|points| points.select(indices)).transpose()?,
            visibility: self.visibility.as_ref().map(select).transpose()?,
            labels: self.labels.as_ref().map(select).transpose()?,
        })
    }

    /// Removes any instance whose box or visible keypoint group is invalid.
    /// The same selection applies to labels and instance masks.
    pub fn sanitize(&self, min_size: f64, min_area: f64) -> Result<Self> {
        let valid_boxes =
            self.boxes.as_ref().map(|boxes| boxes.valid_mask(min_size, min_area)).transpose()?;
        let valid_keypoints = self.valid_keypoint_instances()?;
        let valid = match (valid_boxes, valid_keypoints) {
            (Some(boxes), Some(points)) => {
                boxes.f_logical_and(&points.f_to_device(boxes.device())?)?
            }
            (Some(mask), None) | (None, Some(mask)) => mask,
            (None, None) => return Ok(self.shallow_clone()),
        };
        self.select_instances(&valid.f_nonzero()?.f_squeeze_dim(1)?)
    }

    pub(crate) fn valid_keypoint_instances(&self) -> Result<Option<Tensor>> {
        self.keypoints
            .as_ref()
            .map(|points| {
                let Some(visibility) = &self.visibility else { return points.valid_mask() };
                let [h, w] = points.canvas_size();
                let x = points.tensor().f_select(-1, 0)?;
                let y = points.tensor().f_select(-1, 1)?;
                let inside = x
                    .f_ge(0)?
                    .f_logical_and(&x.f_lt(w)?)?
                    .f_logical_and(&y.f_ge(0)?)?
                    .f_logical_and(&y.f_lt(h)?)?;
                let hidden = visibility.f_to_device(inside.device())?.f_eq(0)?;
                let shape = inside.size();
                let n = shape[0];
                let group = shape[1..].iter().product::<i64>();
                inside.f_logical_or(&hidden)?.f_reshape([n, group])?.f_all_dim(1, false)
            })
            .transpose()
    }

    fn check_canvas(&self, canvas: [i64; 2]) -> Result<()> {
        if canvas != self.canvas_size() {
            return Err(invalid("image and annotation canvas sizes differ"));
        }
        Ok(())
    }

    fn validate_instances(&self) -> Result<()> {
        let sizes = [
            self.boxes.as_ref().map(|v| v.tensor().size()[0]),
            self.masks.as_ref().map(|v| v.tensor().size()[0]),
            self.keypoints.as_ref().map(|v| v.tensor().size()[0]),
            self.labels.as_ref().map(|v| v.size()[0]),
        ];
        let mut sizes = sizes.into_iter().flatten();
        if let Some(n) = sizes.next() {
            if sizes.any(|m| m != n) {
                return Err(invalid("annotation instance counts differ"));
            }
        }
        if let Some(visibility) = &self.visibility {
            let shape = self
                .keypoints
                .as_ref()
                .ok_or_else(|| invalid("visibility requires keypoints"))?
                .tensor()
                .size();
            if visibility.size() != shape[..shape.len() - 1] {
                return Err(invalid("visibility shape does not match keypoint groups"));
            }
        }
        Ok(())
    }
}
