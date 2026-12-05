//! Semantic segmentation models with dense output in input image coordinates.

use super::detection::backbone::ResNetTrunk;
use rth::{
    Result, Tensor,
    nn::{self, ModuleT},
};

#[derive(Debug)]
pub struct SegmentationOutput {
    pub out: Tensor,
    pub aux: Option<Tensor>,
}

#[derive(Debug)]
pub struct SemanticSegmentation {
    backbone: ResNetTrunk,
    classifier: nn::SequentialT,
    aux_classifier: Option<nn::SequentialT>,
}

impl SemanticSegmentation {
    pub fn forward_outputs(&self, input: &Tensor, train: bool) -> SegmentationOutput {
        let shape = input.size();
        let size = [shape[shape.len() - 2], shape[shape.len() - 1]];
        let [_, _, aux, out] = self.backbone.features(input, train);
        SegmentationOutput {
            out: self
                .classifier
                .forward_t(&out, train)
                .upsample_bilinear2d(size, false, None, None),
            aux: self.aux_classifier.as_ref().map(|head| {
                head.forward_t(&aux, train).upsample_bilinear2d(size, false, None, None)
            }),
        }
    }

    /// Named torchvision backbone stage outputs prior to classification.
    pub fn forward_features(&self, input: &Tensor, train: bool) -> [(String, Tensor); 4] {
        self.backbone
            .features(input, train)
            .into_iter()
            .enumerate()
            .map(|(i, x)| (format!("layer{}", i + 1), x))
            .collect::<Vec<_>>()
            .try_into()
            .unwrap()
    }
}

impl ModuleT for SemanticSegmentation {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.forward_outputs(input, train).out
    }
}

fn cbr(path: &nn::Path, input: i64, output: i64, kernel: i64, dilation: i64) -> nn::SequentialT {
    nn::seq_t()
        .add(nn::conv2d(
            path / 0,
            input,
            output,
            kernel,
            nn::ConvConfig {
                dilation,
                padding: (kernel - 1) / 2 * dilation,
                bias: false,
                ..Default::default()
            },
        ))
        .add(nn::batch_norm2d(
            path / 1,
            output,
            nn::BatchNormConfig { ws_init: nn::Init::Const(1.), ..Default::default() },
        ))
        .add_fn(Tensor::relu)
}

fn fcn_head(path: &nn::Path, input: i64, classes: i64) -> nn::SequentialT {
    cbr(path, input, input / 4, 3, 1).add_fn_t(|x, train| x.dropout(0.1, train)).add(nn::conv2d(
        path / 4,
        input / 4,
        classes,
        1,
        Default::default(),
    ))
}

fn aspp(path: &nn::Path, input: i64) -> impl ModuleT + use<> {
    let branches = [
        cbr(&(path / "convs" / 0), input, 256, 1, 1),
        cbr(&(path / "convs" / 1), input, 256, 3, 12),
        cbr(&(path / "convs" / 2), input, 256, 3, 24),
        cbr(&(path / "convs" / 3), input, 256, 3, 36),
    ];
    let pool_path = path / "convs" / 4;
    let pool = nn::seq_t()
        .add(nn::conv2d(&pool_path / 1, input, 256, 1, nn::no_bias()))
        .add(nn::batch_norm2d(
            &pool_path / 2,
            256,
            nn::BatchNormConfig { ws_init: nn::Init::Const(1.), ..Default::default() },
        ))
        .add_fn(Tensor::relu);
    let project =
        cbr(&(path / "project"), 5 * 256, 256, 1, 1).add_fn_t(|x, train| x.dropout(0.5, train));
    nn::func_t(move |x, train| {
        let shape = x.size();
        let mut outputs: Vec<_> =
            branches.iter().map(|branch| branch.forward_t(x, train)).collect();
        outputs.push(pool.forward_t(&x.adaptive_avg_pool2d([1, 1]), train).upsample_bilinear2d(
            [shape[2], shape[3]],
            false,
            None,
            None,
        ));
        project.forward_t(&Tensor::cat(&outputs, 1), train)
    })
}

fn deeplab_head(path: &nn::Path, input: i64, classes: i64) -> nn::SequentialT {
    nn::seq_t()
        .add(aspp(&(path / 0), input))
        .add(nn::conv2d(
            path / 1,
            256,
            256,
            3,
            nn::ConvConfig { padding: 1, bias: false, ..Default::default() },
        ))
        .add(nn::batch_norm2d(
            path / 2,
            256,
            nn::BatchNormConfig { ws_init: nn::Init::Const(1.), ..Default::default() },
        ))
        .add_fn(Tensor::relu)
        .add(nn::conv2d(path / 4, 256, classes, 1, Default::default()))
}

fn resnet_segmenter(
    vs: &nn::Path,
    classes: i64,
    aux: bool,
    counts: [i64; 4],
    deeplab: bool,
) -> Result<SemanticSegmentation> {
    if classes <= 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "segmentation classes must be positive",
        )
        .into());
    }
    let path = vs / "classifier";
    Ok(SemanticSegmentation {
        backbone: ResNetTrunk::build(&(vs / "backbone"), counts, [false, true, true], false)?,
        classifier: if deeplab {
            deeplab_head(&path, 2048, classes)
        } else {
            fcn_head(&path, 2048, classes)
        },
        aux_classifier: aux.then(|| fcn_head(&(vs / "aux_classifier"), 1024, classes)),
    })
}

pub fn fcn_resnet50(vs: &nn::Path, classes: i64, aux: bool) -> Result<SemanticSegmentation> {
    resnet_segmenter(vs, classes, aux, [3, 4, 6, 3], false)
}
pub fn fcn_resnet101(vs: &nn::Path, classes: i64, aux: bool) -> Result<SemanticSegmentation> {
    resnet_segmenter(vs, classes, aux, [3, 4, 23, 3], false)
}
pub fn deeplabv3_resnet50(vs: &nn::Path, classes: i64, aux: bool) -> Result<SemanticSegmentation> {
    resnet_segmenter(vs, classes, aux, [3, 4, 6, 3], true)
}
pub fn deeplabv3_resnet101(vs: &nn::Path, classes: i64, aux: bool) -> Result<SemanticSegmentation> {
    resnet_segmenter(vs, classes, aux, [3, 4, 23, 3], true)
}

pub fn segmentation_loss(output: &SegmentationOutput, target: &Tensor) -> Result<Tensor> {
    let loss = |logits: &Tensor| {
        logits.f_cross_entropy_loss(target, None::<&Tensor>, rth::Reduction::Mean, 255, 0.)
    };
    let main = loss(&output.out)?;
    Ok(if let Some(aux) = &output.aux { main + loss(aux)? * 0.5 } else { main })
}

/// Lite R-ASPP with a dilated MobileNetV3-Large backbone.
#[derive(Debug)]
pub struct Lraspp {
    backbone: nn::SequentialT,
    cbr: nn::SequentialT,
    scale: nn::Conv2D,
    low_classifier: nn::Conv2D,
    high_classifier: nn::Conv2D,
}

impl Lraspp {
    pub fn forward_outputs(&self, input: &Tensor, train: bool) -> SegmentationOutput {
        let stages = self.backbone.forward_all_t(input, train, None);
        let low = &stages[4];
        let high = stages.last().unwrap();
        let size = low.size();
        let scale = high.adaptive_avg_pool2d([1, 1]).apply(&self.scale).sigmoid();
        let high = (self.cbr.forward_t(high, train) * scale)
            .upsample_bilinear2d([size[2], size[3]], false, None, None)
            .apply(&self.high_classifier);
        let logits = high + low.apply(&self.low_classifier);
        let size = input.size();
        SegmentationOutput {
            out: logits.upsample_bilinear2d([size[2], size[3]], false, None, None),
            aux: None,
        }
    }
}

impl ModuleT for Lraspp {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.forward_outputs(input, train).out
    }
}

pub fn lraspp_mobilenet_v3_large(vs: &nn::Path, classes: i64) -> Result<Lraspp> {
    if classes <= 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "segmentation classes must be positive",
        )
        .into());
    }
    let classifier = vs / "classifier";
    Ok(Lraspp {
        backbone: super::mobilenet::v3_large_features(&(vs / "backbone"), true),
        cbr: cbr(&(&classifier / "cbr"), 960, 128, 1, 1),
        scale: nn::conv2d(&classifier / "scale" / "1", 960, 128, 1, nn::no_bias()),
        low_classifier: nn::conv2d(
            &classifier / "low_classifier",
            40,
            classes,
            1,
            Default::default(),
        ),
        high_classifier: nn::conv2d(
            &classifier / "high_classifier",
            128,
            classes,
            1,
            Default::default(),
        ),
    })
}

#[derive(Debug)]
pub struct MobileDeepLabV3 {
    backbone: nn::SequentialT,
    classifier: nn::SequentialT,
    aux_classifier: Option<nn::SequentialT>,
}

impl MobileDeepLabV3 {
    pub fn forward_outputs(&self, input: &Tensor, train: bool) -> SegmentationOutput {
        let size = input.size();
        let size = [size[2], size[3]];
        let stages = self.backbone.forward_all_t(input, train, None);
        SegmentationOutput {
            out: self
                .classifier
                .forward_t(stages.last().unwrap(), train)
                .upsample_bilinear2d(size, false, None, None),
            aux: self.aux_classifier.as_ref().map(|head| {
                head.forward_t(&stages[4], train).upsample_bilinear2d(size, false, None, None)
            }),
        }
    }
}

impl ModuleT for MobileDeepLabV3 {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.forward_outputs(input, train).out
    }
}

pub fn deeplabv3_mobilenet_v3_large(
    vs: &nn::Path,
    classes: i64,
    aux: bool,
) -> Result<MobileDeepLabV3> {
    if classes <= 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "segmentation classes must be positive",
        )
        .into());
    }
    Ok(MobileDeepLabV3 {
        backbone: super::mobilenet::v3_large_features(&(vs / "backbone"), true),
        classifier: deeplab_head(&(vs / "classifier"), 960, classes),
        aux_classifier: aux.then(|| fcn_head(&(vs / "aux_classifier"), 40, classes)),
    })
}
