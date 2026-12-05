//! Object detection models and shared image preprocessing.
mod anchors;
mod auxiliary;
pub(super) mod backbone;
mod dense;
mod faster_rcnn;
mod rpn;
mod ssd;
mod transform;

pub use anchors::AnchorGenerator;
pub use auxiliary::{
    keypointrcnn_resnet50_fpn, keypointrcnn_resnet50_fpn_with_config, maskrcnn_resnet50_fpn,
    maskrcnn_resnet50_fpn_with_config,
};
pub use dense::{
    DenseArchitecture, DenseConfig, DenseDetector, DenseLosses, fcos_resnet50_fpn,
    retinanet_resnet50_fpn,
};
pub use faster_rcnn::{
    Detection, DetectionLosses, FasterRcnn, FasterRcnnConfig, fasterrcnn_resnet50_fpn,
};
pub use rpn::RpnConfig;
pub use ssd::{
    Ssd, SsdArchitecture, SsdConfig, SsdLosses, ssd300_vgg16, ssdlite320_mobilenet_v3_large,
};
pub use transform::{DetectionTransform, ImageBatch};

fn invalid(message: &str) -> rth::RthError {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message).into()
}

pub use auxiliary::maskrcnn_resnet50_fpn_v2;
pub use dense::retinanet_resnet50_fpn_v2;
pub use faster_rcnn::{
    fasterrcnn_mobilenet_v3_large_320_fpn, fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn_v2,
};
