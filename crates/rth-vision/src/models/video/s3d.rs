use rth::{
    Tensor,
    nn::{self, Module, ModuleT},
};

fn conv_norm(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: [i64; 3],
    stride: [i64; 3],
    pad: [i64; 3],
) -> nn::SequentialT {
    let bound = 1.0 / ((input * kernel.iter().product::<i64>()) as f64).sqrt();
    nn::seq_t()
        .add(nn::conv(
            &path / "0",
            input,
            output,
            kernel,
            nn::ConvConfigND {
                stride,
                padding: pad,
                dilation: [1; 3],
                groups: 1,
                bias: false,
                ws_init: nn::Init::Uniform { lo: -bound, up: bound },
                bs_init: nn::Init::Const(0.0),
                padding_mode: nn::PaddingMode::Zeros,
            },
        ))
        .add(nn::batch_norm3d(
            &path / "1",
            output,
            nn::BatchNormConfig {
                eps: 0.001,
                momentum: 0.001,
                ws_init: nn::Init::Const(1.0),
                ..Default::default()
            },
        ))
        .add_fn(Tensor::relu)
}

fn proj(path: nn::Path<'_>, input: i64, output: i64) -> nn::SequentialT {
    conv_norm(path, input, output, [1; 3], [1; 3], [0; 3])
}

fn separable(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: i64,
    stride: i64,
    pad: i64,
) -> nn::SequentialT {
    nn::seq_t()
        .add(conv_norm(
            &path / "0",
            input,
            output,
            [1, kernel, kernel],
            [1, stride, stride],
            [0, pad, pad],
        ))
        .add(conv_norm(&path / "1", output, output, [kernel, 1, 1], [stride, 1, 1], [pad, 0, 0]))
}

fn inception(path: nn::Path<'_>, input: i64, widths: [i64; 6]) -> impl ModuleT + use<> {
    let [b0, m1, b1, m2, b2, b3] = widths;
    let paths = [
        proj(&path / "branch0", input, b0),
        nn::seq_t().add(proj(&path / "branch1" / "0", input, m1)).add(separable(
            &path / "branch1" / "1",
            m1,
            b1,
            3,
            1,
            1,
        )),
        nn::seq_t().add(proj(&path / "branch2" / "0", input, m2)).add(separable(
            &path / "branch2" / "1",
            m2,
            b2,
            3,
            1,
            1,
        )),
        nn::seq_t().add_fn(|x| x.max_pool3d([3; 3], [1; 3], [1; 3], [1; 3], false)).add(proj(
            &path / "branch3" / "1",
            input,
            b3,
        )),
    ];
    nn::func_t(move |x, train| {
        Tensor::cat(&paths.iter().map(|b| b.forward_t(x, train)).collect::<Vec<_>>(), 1)
    })
}

/// Separable 3-D convolutional network for video classification.
#[derive(Debug)]
pub struct S3D {
    features: nn::SequentialT,
    classifier: nn::Conv3D,
    dropout: f64,
}

impl S3D {
    pub fn new(path: &nn::Path<'_>, classes: i64, dropout: f64) -> Self {
        let f = path / "features";
        let spatial_pool =
            |x: &Tensor| x.max_pool3d([1, 3, 3], [1, 2, 2], [0, 1, 1], [1; 3], false);
        let features = nn::seq_t()
            .add(separable(&f / "0", 3, 64, 7, 2, 3))
            .add_fn(spatial_pool)
            .add(proj(&f / "2", 64, 64))
            .add(separable(&f / "3", 64, 192, 3, 1, 1))
            .add_fn(spatial_pool)
            .add(inception(&f / "5", 192, [64, 96, 128, 16, 32, 32]))
            .add(inception(&f / "6", 256, [128, 128, 192, 32, 96, 64]))
            .add_fn(|x| x.max_pool3d([3; 3], [2; 3], [1; 3], [1; 3], false))
            .add(inception(&f / "8", 480, [192, 96, 208, 16, 48, 64]))
            .add(inception(&f / "9", 512, [160, 112, 224, 24, 64, 64]))
            .add(inception(&f / "10", 512, [128, 128, 256, 24, 64, 64]))
            .add(inception(&f / "11", 512, [112, 144, 288, 32, 64, 64]))
            .add(inception(&f / "12", 528, [256, 160, 320, 32, 128, 128]))
            .add_fn(|x| x.max_pool3d([2; 3], [2; 3], [0; 3], [1; 3], false))
            .add(inception(&f / "14", 832, [256, 160, 320, 32, 128, 128]))
            .add(inception(&f / "15", 832, [384, 192, 384, 48, 128, 128]));
        let init = nn::Init::Uniform { lo: -0.03125, up: 0.03125 };
        let classifier = nn::conv3d(
            path / "classifier" / "1",
            1024,
            classes,
            1,
            nn::ConvConfig { ws_init: init, bs_init: init, ..Default::default() },
        );
        Self { features, classifier, dropout }
    }

    pub fn features_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.features.forward_t(xs, train)
    }
}

impl ModuleT for S3D {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        let x = self
            .features_t(xs, train)
            .avg_pool3d([2, 7, 7], [1; 3], [0; 3], false, true, None)
            .dropout(self.dropout, train);
        self.classifier.forward(&x).mean_dim([2i64, 3, 4].as_slice(), false, None)
    }
}

pub fn s3d(path: &nn::Path<'_>, classes: i64) -> S3D {
    S3D::new(path, classes, 0.2)
}
