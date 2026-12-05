//! Lookup and construction of native vision models.

use std::io;

use rth::{Result, RthError, Tensor, nn};

use super::detection::{
    DenseDetector, DenseLosses, Detection, DetectionLosses, FasterRcnn, Ssd, SsdLosses,
};
use super::optical_flow::Raft;
use super::segmentation::{Lraspp, MobileDeepLabV3, SegmentationOutput, SemanticSegmentation};
use super::weights::{ModelWeights, get_weight};
use crate::tv_tensors::Sample;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTask {
    ImageClassification,
    VideoClassification,
    Detection,
    SemanticSegmentation,
    OpticalFlow,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelConfig {
    /// Defaults to the category count of the default weights, or 1000.
    pub num_classes: Option<i64>,
    /// Creates auxiliary semantic segmentation heads when the model supports one.
    pub auxiliary: bool,
    /// Number of joints in keypoint detection.
    pub num_keypoints: i64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self { num_classes: None, auxiliary: true, num_keypoints: 17 }
    }
}

pub trait Segmenter: nn::ModuleT {
    fn segment_t(&self, input: &Tensor, train: bool) -> SegmentationOutput;
}

macro_rules! segmenter {
    ($($model:ty),+ $(,)?) => {$(
        impl Segmenter for $model {
            fn segment_t(&self, input: &Tensor, train: bool) -> SegmentationOutput {
                self.forward_outputs(input, train)
            }
        }
    )+};
}
segmenter!(SemanticSegmentation, MobileDeepLabV3, Lraspp);

pub enum VisionModel {
    ImageClassification(Box<dyn nn::ModuleT>),
    VideoClassification(Box<dyn nn::ModuleT>),
    Detection(DetectionModel),
    SemanticSegmentation(Box<dyn Segmenter>),
    OpticalFlow(Box<Raft>),
}

/// Typed detector variants with a common batched inference entry point.
pub enum DetectionModel {
    Rcnn(Box<FasterRcnn>),
    Dense(Box<DenseDetector>),
    Ssd(Box<Ssd>),
}

/// Model-specific loss terms with a common combined training objective.
pub enum ModelDetectionLosses {
    Rcnn(DetectionLosses),
    Dense(DenseLosses),
    Ssd(SsdLosses),
}

impl ModelDetectionLosses {
    pub fn total(&self) -> Tensor {
        match self {
            Self::Rcnn(losses) => losses.total(),
            Self::Dense(losses) => losses.total(),
            Self::Ssd(losses) => losses.total(),
        }
    }
}

impl DetectionModel {
    pub fn predict(&self, images: &[Tensor]) -> Result<Vec<Detection>> {
        match self {
            Self::Rcnn(model) => model.predict(images),
            Self::Dense(model) => model.predict(images),
            Self::Ssd(model) => model.predict(images),
        }
    }

    pub fn train(&self, samples: &[Sample]) -> Result<ModelDetectionLosses> {
        match self {
            Self::Rcnn(model) => model.train(samples).map(ModelDetectionLosses::Rcnn),
            Self::Dense(model) => model.train(samples).map(ModelDetectionLosses::Dense),
            Self::Ssd(model) => model.train(samples).map(ModelDetectionLosses::Ssd),
        }
    }
}

type Builder = fn(&nn::Path<'_>, i64, ModelConfig) -> Result<VisionModel>;

#[derive(Debug)]
pub struct ModelEntry {
    pub name: &'static str,
    pub task: ModelTask,
    builder: Builder,
}

impl ModelEntry {
    pub fn default_weights(&self) -> Option<&'static ModelWeights> {
        get_weight(self.name, "DEFAULT").ok()
    }

    pub fn build(&self, path: &nn::Path<'_>, config: ModelConfig) -> Result<VisionModel> {
        let classes = config.num_classes.unwrap_or_else(|| {
            self.default_weights()
                .filter(|weights| !weights.categories().is_empty())
                .map(|weights| weights.categories().len() as i64)
                .unwrap_or(1000)
        });
        if classes <= 0 {
            return Err(invalid("model category count must be positive"));
        }
        (self.builder)(path, classes, config)
    }
}

pub fn list_models(task: Option<ModelTask>) -> Vec<&'static str> {
    let mut models: Vec<_> = MODELS
        .iter()
        .filter(|entry| task.is_none_or(|task| entry.task == task))
        .map(|entry| entry.name)
        .collect();
    models.sort_unstable();
    models
}

pub fn get_model_entry(name: &str) -> Result<&'static ModelEntry> {
    MODELS
        .iter()
        .find(|entry| entry.name.eq_ignore_ascii_case(name))
        .ok_or_else(|| invalid(format!("unknown native vision model {name:?}")))
}

pub fn get_model(name: &str, path: &nn::Path<'_>, config: ModelConfig) -> Result<VisionModel> {
    get_model_entry(name)?.build(path, config)
}

macro_rules! entry {
    ($name:ident, $task:ident, $builder:path) => {
        entry!(stringify!($name), $task, $builder)
    };
    ($name:expr, $task:ident, $builder:path) => {
        ModelEntry {
            name: $name,
            task: ModelTask::$task,
            builder: |path, classes, _| Ok(VisionModel::$task(Box::new($builder(path, classes)))),
        }
    };
}

macro_rules! segmentation_entry {
    ($name:ident) => {
        ModelEntry {
            name: stringify!($name),
            task: ModelTask::SemanticSegmentation,
            builder: |path, classes, config| {
                let model = super::segmentation::$name(path, classes, config.auxiliary)?;
                Ok(VisionModel::SemanticSegmentation(Box::new(model)))
            },
        }
    };
}

macro_rules! detection_entry {
    ($name:ident, $family:ident) => {
        ModelEntry {
            name: stringify!($name),
            task: ModelTask::Detection,
            builder: |path, classes, _| {
                Ok(VisionModel::Detection(DetectionModel::$family(Box::new(
                    super::detection::$name(path, classes)?,
                ))))
            },
        }
    };
}

macro_rules! dinov2_entry {
    ($name:expr, $builder:path) => {
        ModelEntry {
            name: $name,
            task: ModelTask::ImageClassification,
            builder: |path, classes, _| {
                if classes != 1000 {
                    return Err(invalid("DINOv2 linear classifiers have 1000 categories"));
                }
                Ok(VisionModel::ImageClassification(Box::new($builder(path))))
            },
        }
    };
}

static MODELS: &[ModelEntry] = &[
    dinov2_entry!("dinov2_vits14", super::dinov2::vit_small),
    dinov2_entry!("dinov2_vitb14", super::dinov2::vit_base),
    dinov2_entry!("dinov2_vitl14", super::dinov2::vit_large),
    dinov2_entry!("dinov2_vitg14", super::dinov2::vit_giant),
    entry!(alexnet, ImageClassification, super::alexnet::torchvision_alexnet),
    entry!(convnext_tiny, ImageClassification, super::convnext::convnext_tiny),
    entry!(convnext_small, ImageClassification, super::convnext::convnext_small),
    entry!(convnext_base, ImageClassification, super::convnext::convnext_base),
    entry!(convnext_large, ImageClassification, super::convnext::convnext_large),
    entry!(densenet121, ImageClassification, super::densenet::torchvision_densenet121),
    entry!(densenet161, ImageClassification, super::densenet::torchvision_densenet161),
    entry!(densenet169, ImageClassification, super::densenet::torchvision_densenet169),
    entry!(densenet201, ImageClassification, super::densenet::torchvision_densenet201),
    entry!(googlenet, ImageClassification, super::googlenet::googlenet),
    entry!(maxvit_t, ImageClassification, super::maxvit::maxvit_t),
    entry!(mnasnet0_5, ImageClassification, super::mnasnet::mnasnet0_5),
    entry!(mnasnet0_75, ImageClassification, super::mnasnet::mnasnet0_75),
    entry!(mnasnet1_0, ImageClassification, super::mnasnet::mnasnet1_0),
    entry!(mnasnet1_3, ImageClassification, super::mnasnet::mnasnet1_3),
    entry!(mobilenet_v3_large, ImageClassification, super::mobilenet::mobilenet_v3_large),
    entry!(mobilenet_v3_small, ImageClassification, super::mobilenet::mobilenet_v3_small),
    entry!(resnet18, ImageClassification, super::resnet::resnet18),
    entry!(resnet34, ImageClassification, super::resnet::resnet34),
    entry!(resnet50, ImageClassification, super::resnet::resnet50),
    entry!(resnet101, ImageClassification, super::resnet::resnet101),
    entry!(resnet152, ImageClassification, super::resnet::resnet152),
    entry!(resnext50_32x4d, ImageClassification, super::resnet::resnext50_32x4d),
    entry!(resnext101_32x8d, ImageClassification, super::resnet::resnext101_32x8d),
    entry!(resnext101_64x4d, ImageClassification, super::resnet::resnext101_64x4d),
    entry!(wide_resnet50_2, ImageClassification, super::resnet::wide_resnet50_2),
    entry!(wide_resnet101_2, ImageClassification, super::resnet::wide_resnet101_2),
    entry!(shufflenet_v2_x0_5, ImageClassification, super::shufflenetv2::shufflenet_v2_x0_5),
    entry!(shufflenet_v2_x1_0, ImageClassification, super::shufflenetv2::shufflenet_v2_x1_0),
    entry!(shufflenet_v2_x1_5, ImageClassification, super::shufflenetv2::shufflenet_v2_x1_5),
    entry!(shufflenet_v2_x2_0, ImageClassification, super::shufflenetv2::shufflenet_v2_x2_0),
    entry!(swin_t, ImageClassification, super::swin_transformer::swin_t),
    entry!(swin_s, ImageClassification, super::swin_transformer::swin_s),
    entry!(swin_b, ImageClassification, super::swin_transformer::swin_b),
    entry!(swin_v2_t, ImageClassification, super::swin_transformer::swin_v2_t),
    entry!(swin_v2_s, ImageClassification, super::swin_transformer::swin_v2_s),
    entry!(swin_v2_b, ImageClassification, super::swin_transformer::swin_v2_b),
    entry!(vit_b_16, ImageClassification, super::vision_transformer::vit_b_16),
    entry!(vit_b_32, ImageClassification, super::vision_transformer::vit_b_32),
    entry!(vit_l_16, ImageClassification, super::vision_transformer::vit_l_16),
    entry!(vit_l_32, ImageClassification, super::vision_transformer::vit_l_32),
    entry!(vit_h_14, ImageClassification, super::vision_transformer::vit_h_14),
    entry!(vgg11, ImageClassification, super::vgg::vgg11),
    entry!(vgg11_bn, ImageClassification, super::vgg::vgg11_bn),
    entry!(vgg13, ImageClassification, super::vgg::vgg13),
    entry!(vgg13_bn, ImageClassification, super::vgg::vgg13_bn),
    entry!(vgg16, ImageClassification, super::vgg::vgg16),
    entry!(vgg16_bn, ImageClassification, super::vgg::vgg16_bn),
    entry!(vgg19, ImageClassification, super::vgg::vgg19),
    entry!(vgg19_bn, ImageClassification, super::vgg::vgg19_bn),
    entry!(regnet_x_400mf, ImageClassification, super::regnet::regnet_x_400mf),
    entry!(regnet_x_800mf, ImageClassification, super::regnet::regnet_x_800mf),
    entry!(regnet_x_1_6gf, ImageClassification, super::regnet::regnet_x_1_6gf),
    entry!(regnet_x_3_2gf, ImageClassification, super::regnet::regnet_x_3_2gf),
    entry!(regnet_x_8gf, ImageClassification, super::regnet::regnet_x_8gf),
    entry!(regnet_x_16gf, ImageClassification, super::regnet::regnet_x_16gf),
    entry!(regnet_x_32gf, ImageClassification, super::regnet::regnet_x_32gf),
    entry!(regnet_y_400mf, ImageClassification, super::regnet::regnet_y_400mf),
    entry!(regnet_y_800mf, ImageClassification, super::regnet::regnet_y_800mf),
    entry!(regnet_y_1_6gf, ImageClassification, super::regnet::regnet_y_1_6gf),
    entry!(regnet_y_3_2gf, ImageClassification, super::regnet::regnet_y_3_2gf),
    entry!(regnet_y_8gf, ImageClassification, super::regnet::regnet_y_8gf),
    entry!(regnet_y_16gf, ImageClassification, super::regnet::regnet_y_16gf),
    entry!(regnet_y_32gf, ImageClassification, super::regnet::regnet_y_32gf),
    entry!(regnet_y_128gf, ImageClassification, super::regnet::regnet_y_128gf),
    entry!(efficientnet_v2_s, ImageClassification, super::efficientnet::efficientnet_v2_s),
    entry!(efficientnet_v2_m, ImageClassification, super::efficientnet::efficientnet_v2_m),
    entry!(efficientnet_v2_l, ImageClassification, super::efficientnet::efficientnet_v2_l),
    entry!(inception_v3, ImageClassification, super::inception::inception_v3),
    entry!(squeezenet1_0, ImageClassification, super::squeezenet::v1_0),
    entry!(squeezenet1_1, ImageClassification, super::squeezenet::v1_1),
    entry!(mobilenet_v2, ImageClassification, super::mobilenet::v2),
    entry!(efficientnet_b0, ImageClassification, super::efficientnet::efficientnet_b0),
    entry!(efficientnet_b1, ImageClassification, super::efficientnet::efficientnet_b1),
    entry!(efficientnet_b2, ImageClassification, super::efficientnet::efficientnet_b2),
    entry!(efficientnet_b3, ImageClassification, super::efficientnet::efficientnet_b3),
    entry!(efficientnet_b4, ImageClassification, super::efficientnet::efficientnet_b4),
    entry!(efficientnet_b5, ImageClassification, super::efficientnet::efficientnet_b5),
    entry!(efficientnet_b6, ImageClassification, super::efficientnet::efficientnet_b6),
    entry!(efficientnet_b7, ImageClassification, super::efficientnet::efficientnet_b7),
    entry!(convmixer_1536_20, ImageClassification, super::convmixer::c1536_20),
    entry!(convmixer_1024_20, ImageClassification, super::convmixer::c1024_20),
    entry!(mvit_v1_b, VideoClassification, super::video::mvit_v1_b),
    entry!(mvit_v2_s, VideoClassification, super::video::mvit_v2_s),
    entry!(r3d_18, VideoClassification, super::video::r3d_18),
    entry!(mc3_18, VideoClassification, super::video::mc3_18),
    entry!(r2plus1d_18, VideoClassification, super::video::r2plus1d_18),
    entry!(s3d, VideoClassification, super::video::s3d),
    entry!(swin3d_t, VideoClassification, super::video::swin3d_t),
    entry!(swin3d_s, VideoClassification, super::video::swin3d_s),
    entry!(swin3d_b, VideoClassification, super::video::swin3d_b),
    detection_entry!(fasterrcnn_resnet50_fpn, Rcnn),
    detection_entry!(fasterrcnn_resnet50_fpn_v2, Rcnn),
    detection_entry!(fasterrcnn_mobilenet_v3_large_fpn, Rcnn),
    detection_entry!(fasterrcnn_mobilenet_v3_large_320_fpn, Rcnn),
    detection_entry!(maskrcnn_resnet50_fpn, Rcnn),
    detection_entry!(maskrcnn_resnet50_fpn_v2, Rcnn),
    detection_entry!(retinanet_resnet50_fpn, Dense),
    detection_entry!(retinanet_resnet50_fpn_v2, Dense),
    detection_entry!(fcos_resnet50_fpn, Dense),
    detection_entry!(ssd300_vgg16, Ssd),
    detection_entry!(ssdlite320_mobilenet_v3_large, Ssd),
    ModelEntry {
        name: "keypointrcnn_resnet50_fpn",
        task: ModelTask::Detection,
        builder: |path, classes, config| {
            let model =
                super::detection::keypointrcnn_resnet50_fpn(path, classes, config.num_keypoints)?;
            Ok(VisionModel::Detection(DetectionModel::Rcnn(Box::new(model))))
        },
    },
    segmentation_entry!(fcn_resnet50),
    segmentation_entry!(fcn_resnet101),
    segmentation_entry!(deeplabv3_resnet50),
    segmentation_entry!(deeplabv3_resnet101),
    segmentation_entry!(deeplabv3_mobilenet_v3_large),
    ModelEntry {
        name: "lraspp_mobilenet_v3_large",
        task: ModelTask::SemanticSegmentation,
        builder: |path, classes, _| {
            Ok(VisionModel::SemanticSegmentation(Box::new(
                super::segmentation::lraspp_mobilenet_v3_large(path, classes)?,
            )))
        },
    },
    ModelEntry {
        name: "raft_large",
        task: ModelTask::OpticalFlow,
        builder: |path, _, _| {
            Ok(VisionModel::OpticalFlow(Box::new(super::optical_flow::raft_large(path))))
        },
    },
    ModelEntry {
        name: "raft_small",
        task: ModelTask::OpticalFlow,
        builder: |path, _, _| {
            Ok(VisionModel::OpticalFlow(Box::new(super::optical_flow::raft_small(path))))
        },
    },
];

fn invalid(message: impl Into<String>) -> RthError {
    io::Error::new(io::ErrorKind::InvalidInput, message.into()).into()
}
