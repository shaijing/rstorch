//! Computer vision models.

pub mod alexnet;
pub mod convmixer;
pub mod convnext;
pub mod densenet;
pub mod detection;
pub mod dinov2;
pub mod efficientnet;
pub mod feature_extraction;
pub mod googlenet;
pub mod inception;
pub mod maxvit;
pub mod mnasnet;
pub mod mobilenet;
pub mod optical_flow;
pub mod pretrained;
pub mod quantization;
pub mod registry;
pub mod regnet;
pub mod resnet;
pub mod segmentation;
pub mod shufflenetv2;
pub mod squeezenet;
pub mod swin_transformer;
pub mod vgg;
pub mod video;
pub mod vision_transformer;
pub mod weights;

pub use pretrained::{PretrainedModel, get_pretrained_model};
pub use registry::{
    DetectionModel, ModelConfig, ModelDetectionLosses, ModelEntry, ModelTask, VisionModel,
    get_model, get_model_entry, list_models,
};
pub use weights::{get_model_weights, get_weight, get_weight_by_name};
