//! ResNet implementation.
//!
//! See "Deep Residual Learning for Image Recognition" He et al. 2015
//! <https://arxiv.org/abs/1512.03385>
use rth::{nn, nn::Conv2D, nn::FuncT, nn::ModuleT};

fn conv2d(p: nn::Path, c_in: i64, c_out: i64, ksize: i64, padding: i64, stride: i64) -> Conv2D {
    let conv2d_cfg = nn::ConvConfig { stride, padding, bias: false, ..Default::default() };
    nn::conv2d(p, c_in, c_out, ksize, conv2d_cfg)
}

fn downsample(p: nn::Path, c_in: i64, c_out: i64, stride: i64) -> impl ModuleT + use<> {
    if stride != 1 || c_in != c_out {
        nn::seq_t().add(conv2d(&p / "0", c_in, c_out, 1, 0, stride)).add(nn::batch_norm2d(
            &p / "1",
            c_out,
            Default::default(),
        ))
    } else {
        nn::seq_t()
    }
}

fn basic_block(p: nn::Path, c_in: i64, c_out: i64, stride: i64) -> impl ModuleT + use<> {
    let conv1 = conv2d(&p / "conv1", c_in, c_out, 3, 1, stride);
    let bn1 = nn::batch_norm2d(&p / "bn1", c_out, Default::default());
    let conv2 = conv2d(&p / "conv2", c_out, c_out, 3, 1, 1);
    let bn2 = nn::batch_norm2d(&p / "bn2", c_out, Default::default());
    let downsample = downsample(&p / "downsample", c_in, c_out, stride);
    nn::func_t(move |xs, train| {
        let ys = xs.apply(&conv1).apply_t(&bn1, train).relu().apply(&conv2).apply_t(&bn2, train);
        (xs.apply_t(&downsample, train) + ys).relu()
    })
}

fn basic_layer(p: nn::Path, c_in: i64, c_out: i64, stride: i64, cnt: i64) -> nn::SequentialT {
    let mut layer = nn::seq_t().add(basic_block(&p / "0", c_in, c_out, stride));
    for block_index in 1..cnt {
        layer = layer.add(basic_block(&p / &block_index.to_string(), c_out, c_out, 1))
    }
    layer
}

/// ResNet-18 or ResNet-34 with named intermediate stages.
#[derive(Debug)]
pub struct NamedResNet {
    conv1: Conv2D,
    bn1: nn::BatchNorm,
    layers: [nn::SequentialT; 4],
    fc: Option<nn::Linear>,
}

impl NamedResNet {
    fn basic(p: &nn::Path, classes: Option<i64>, blocks: [i64; 4]) -> Self {
        Self {
            conv1: conv2d(p / "conv1", 3, 64, 7, 3, 2),
            bn1: nn::batch_norm2d(p / "bn1", 64, Default::default()),
            layers: [
                basic_layer(p / "layer1", 64, 64, 1, blocks[0]),
                basic_layer(p / "layer2", 64, 128, 2, blocks[1]),
                basic_layer(p / "layer3", 128, 256, 2, blocks[2]),
                basic_layer(p / "layer4", 256, 512, 2, blocks[3]),
            ],
            fc: classes.map(|count| nn::linear(p / "fc", 512, count, Default::default())),
        }
    }
}

impl ModuleT for NamedResNet {
    fn forward_t(&self, input: &rth::Tensor, train: bool) -> rth::Tensor {
        super::feature_extraction::FeatureSource::forward_with_features_t(
            self,
            input,
            train,
            &mut |_, _| {},
        )
    }
}

impl super::feature_extraction::FeatureSource for NamedResNet {
    fn feature_nodes(&self) -> Vec<String> {
        [
            "conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool",
            "flatten",
        ]
        .into_iter()
        .chain(self.fc.as_ref().map(|_| "fc"))
        .map(str::to_owned)
        .collect()
    }

    fn forward_with_features_t(
        &self,
        xs: &rth::Tensor,
        train: bool,
        visit: &mut dyn FnMut(&str, &rth::Tensor),
    ) -> rth::Tensor {
        let xs = xs.apply(&self.conv1);
        visit("conv1", &xs);
        let xs = xs.apply_t(&self.bn1, train);
        visit("bn1", &xs);
        let xs = xs.relu();
        visit("relu", &xs);
        let mut xs = xs.max_pool2d([3, 3], [2, 2], [1, 1], [1, 1], false);
        visit("maxpool", &xs);
        for (layer, name) in self.layers.iter().zip(["layer1", "layer2", "layer3", "layer4"]) {
            xs = xs.apply_t(layer, train);
            visit(name, &xs);
        }
        let xs = xs.adaptive_avg_pool2d([1, 1]);
        visit("avgpool", &xs);
        let xs = xs.flat_view();
        visit("flatten", &xs);
        if let Some(fc) = &self.fc {
            let xs = xs.apply(fc);
            visit("fc", &xs);
            xs
        } else {
            xs
        }
    }
}

pub fn resnet18_with_features(p: &nn::Path, classes: Option<i64>) -> NamedResNet {
    NamedResNet::basic(p, classes, [2, 2, 2, 2])
}

pub fn resnet34_with_features(p: &nn::Path, classes: Option<i64>) -> NamedResNet {
    NamedResNet::basic(p, classes, [3, 4, 6, 3])
}

fn resnet(
    p: &nn::Path,
    nclasses: Option<i64>,
    c1: i64,
    c2: i64,
    c3: i64,
    c4: i64,
) -> FuncT<'static> {
    let model = NamedResNet::basic(p, nclasses, [c1, c2, c3, c4]);
    nn::func_t(move |input, train| model.forward_t(input, train))
}

/// Creates a ResNet-18 model.
///
/// Pre-trained weights can be downloaded at the following link:
/// <https://github.com/LaurentMazare/tch-rs/releases/download/untagged-eb220e5c19f9bb250bd1/resnet18.ot>
pub fn resnet18(p: &nn::Path, num_classes: i64) -> FuncT<'static> {
    resnet(p, Some(num_classes), 2, 2, 2, 2)
}

pub fn resnet18_no_final_layer(p: &nn::Path) -> FuncT<'static> {
    resnet(p, None, 2, 2, 2, 2)
}

/// Creates a ResNet-34 model.
///
/// Pre-trained weights can be downloaded at the following link:
/// <https://github.com/LaurentMazare/tch-rs/releases/download/untagged-eb220e5c19f9bb250bd1/resnet34.ot>
pub fn resnet34(p: &nn::Path, num_classes: i64) -> FuncT<'static> {
    resnet(p, Some(num_classes), 3, 4, 6, 3)
}

pub fn resnet34_no_final_layer(p: &nn::Path) -> FuncT<'static> {
    resnet(p, None, 3, 4, 6, 3)
}

// Bottleneck versions for ResNet 50, 101, and 152.

fn bottleneck_block(
    p: nn::Path,
    c_in: i64,
    c_out: i64,
    stride: i64,
    groups: i64,
    base_width: i64,
) -> impl ModuleT + use<> {
    let e_dim = 4 * c_out;
    let width = (c_out * base_width / 64) * groups;
    let conv1 = conv2d(&p / "conv1", c_in, width, 1, 0, 1);
    let bn1 = nn::batch_norm2d(&p / "bn1", width, Default::default());
    let cfg = nn::ConvConfig { stride, padding: 1, groups, bias: false, ..Default::default() };
    let conv2 = nn::conv2d(&p / "conv2", width, width, 3, cfg);
    let bn2 = nn::batch_norm2d(&p / "bn2", width, Default::default());
    let conv3 = conv2d(&p / "conv3", width, e_dim, 1, 0, 1);
    let bn3 = nn::batch_norm2d(&p / "bn3", e_dim, Default::default());
    let downsample = downsample(&p / "downsample", c_in, e_dim, stride);
    nn::func_t(move |xs, train| {
        let ys = xs
            .apply(&conv1)
            .apply_t(&bn1, train)
            .relu()
            .apply(&conv2)
            .apply_t(&bn2, train)
            .relu()
            .apply(&conv3)
            .apply_t(&bn3, train);
        (xs.apply_t(&downsample, train) + ys).relu()
    })
}

fn bottleneck_layer(
    p: nn::Path,
    c_in: i64,
    c_out: i64,
    stride: i64,
    cnt: i64,
    groups: i64,
    base_width: i64,
) -> impl ModuleT + use<> {
    let mut layer =
        nn::seq_t().add(bottleneck_block(&p / "0", c_in, c_out, stride, groups, base_width));
    for block_index in 1..cnt {
        layer = layer.add(bottleneck_block(
            &p / &block_index.to_string(),
            4 * c_out,
            c_out,
            1,
            groups,
            base_width,
        ))
    }
    layer
}

fn bottleneck_resnet(
    p: &nn::Path,
    nclasses: Option<i64>,
    c1: i64,
    c2: i64,
    c3: i64,
    c4: i64,
    groups: i64,
    base_width: i64,
) -> impl ModuleT + use<> {
    let conv1 = conv2d(p / "conv1", 3, 64, 7, 3, 2);
    let bn1 = nn::batch_norm2d(p / "bn1", 64, Default::default());
    let layer1 = bottleneck_layer(p / "layer1", 64, 64, 1, c1, groups, base_width);
    let layer2 = bottleneck_layer(p / "layer2", 4 * 64, 128, 2, c2, groups, base_width);
    let layer3 = bottleneck_layer(p / "layer3", 4 * 128, 256, 2, c3, groups, base_width);
    let layer4 = bottleneck_layer(p / "layer4", 4 * 256, 512, 2, c4, groups, base_width);
    let fc = nclasses.map(|n| nn::linear(p / "fc", 4 * 512, n, Default::default()));
    nn::func_t(move |xs, train| {
        xs.apply(&conv1)
            .apply_t(&bn1, train)
            .relu()
            .max_pool2d([3, 3], [2, 2], [1, 1], [1, 1], false)
            .apply_t(&layer1, train)
            .apply_t(&layer2, train)
            .apply_t(&layer3, train)
            .apply_t(&layer4, train)
            .adaptive_avg_pool2d([1, 1])
            .flat_view()
            .apply_opt(&fc)
    })
}

pub fn resnet50(p: &nn::Path, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 4, 6, 3, 1, 64)
}

pub fn resnet50_no_final_layer(p: &nn::Path) -> impl ModuleT + use<> {
    bottleneck_resnet(p, None, 3, 4, 6, 3, 1, 64)
}

pub fn resnet101(p: &nn::Path, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 4, 23, 3, 1, 64)
}

pub fn resnet101_no_final_layer(p: &nn::Path) -> impl ModuleT + use<> {
    bottleneck_resnet(p, None, 3, 4, 23, 3, 1, 64)
}

pub fn resnet152(p: &nn::Path, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 8, 36, 3, 1, 64)
}

pub fn resnet150_no_final_layer(p: &nn::Path) -> impl ModuleT + use<> {
    bottleneck_resnet(p, None, 3, 8, 36, 3, 1, 64)
}

/// Constructs torchvision's `resnext50_32x4d` classifier.
pub fn resnext50_32x4d(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 4, 6, 3, 32, 4)
}

/// Constructs torchvision's `resnext101_32x8d` classifier.
pub fn resnext101_32x8d(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 4, 23, 3, 32, 8)
}

/// Constructs torchvision's `resnext101_64x4d` classifier.
pub fn resnext101_64x4d(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 4, 23, 3, 64, 4)
}

/// Constructs torchvision's `wide_resnet50_2` classifier.
pub fn wide_resnet50_2(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 4, 6, 3, 1, 128)
}

/// Constructs torchvision's `wide_resnet101_2` classifier.
pub fn wide_resnet101_2(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
    bottleneck_resnet(p, Some(num_classes), 3, 4, 23, 3, 1, 128)
}
