//! Vision Transformers with torchvision-compatible parameter paths.

use rth::nn::{Init, ModuleT};
use rth::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct VisionTransformerConfig {
    pub image_size: i64,
    pub patch_size: i64,
    pub layers: i64,
    pub heads: i64,
    pub hidden_dim: i64,
    pub mlp_dim: i64,
    pub dropout: f64,
    pub attention_dropout: f64,
    pub representation_size: Option<i64>,
    pub num_classes: i64,
}

#[derive(Debug)]
struct EncoderBlock {
    first_norm: nn::LayerNorm,
    projection_weight: Tensor,
    projection_bias: Tensor,
    output: nn::Linear,
    second_norm: nn::LayerNorm,
    expand: nn::Linear,
    contract: nn::Linear,
}

impl EncoderBlock {
    fn new(p: &nn::Path<'_>, cfg: VisionTransformerConfig) -> Self {
        let d = cfg.hidden_dim;
        let norm = nn::LayerNormConfig { eps: 1e-6, ..Default::default() };
        let attention = p / "self_attention";
        let mlp = nn::LinearConfig {
            ws_init: Init::Xavier { dist: nn::init::NormalOrUniform::Uniform, gain: 1.0 },
            bs_init: Some(Init::Randn { mean: 0.0, stdev: 1e-6 }),
            ..Default::default()
        };
        Self {
            projection_weight: attention.var("in_proj_weight", &[3 * d, d], mlp.ws_init),
            projection_bias: attention.zeros("in_proj_bias", &[3 * d]),
            output: nn::linear(
                &attention / "out_proj",
                d,
                d,
                nn::LinearConfig { bs_init: Some(Init::Const(0.0)), ..Default::default() },
            ),
            first_norm: nn::layer_norm(p / "ln_1", vec![d], norm),
            second_norm: nn::layer_norm(p / "ln_2", vec![d], norm),
            expand: nn::linear(p / "mlp" / 0, d, cfg.mlp_dim, mlp),
            contract: nn::linear(p / "mlp" / 3, cfg.mlp_dim, d, mlp),
        }
    }

    fn forward(&self, x: &Tensor, cfg: VisionTransformerConfig, train: bool) -> Tensor {
        let sizes = x.size();
        let [b, s, d] = [sizes[0], sizes[1], cfg.hidden_dim];
        let projection = x
            .apply(&self.first_norm)
            .linear(&self.projection_weight, Some(&self.projection_bias))
            .reshape([b, s, 3, cfg.heads, d / cfg.heads])
            .permute([2, 0, 3, 1, 4]);
        let attention = Tensor::scaled_dot_product_attention(
            &projection.get(0),
            &projection.get(1),
            &projection.get(2),
            None::<&Tensor>,
            if train { cfg.attention_dropout } else { 0.0 },
            false,
            None,
            false,
        );
        let x = x + attention
            .transpose(1, 2)
            .reshape([b, s, d])
            .apply(&self.output)
            .dropout(cfg.dropout, train);
        let residual = x
            .apply(&self.second_norm)
            .apply(&self.expand)
            .gelu("none")
            .dropout(cfg.dropout, train)
            .apply(&self.contract)
            .dropout(cfg.dropout, train);
        x + residual
    }
}

#[derive(Debug)]
pub struct VisionTransformer {
    config: VisionTransformerConfig,
    patches: nn::Conv2D,
    class_token: Tensor,
    position: Tensor,
    blocks: Vec<EncoderBlock>,
    encoder_norm: nn::LayerNorm,
    head: nn::Sequential,
}

impl VisionTransformer {
    pub fn new(p: &nn::Path<'_>, cfg: VisionTransformerConfig) -> Self {
        assert!(cfg.image_size > 0 && cfg.patch_size > 0 && cfg.image_size % cfg.patch_size == 0);
        assert!(cfg.hidden_dim > 0 && cfg.heads > 0 && cfg.hidden_dim % cfg.heads == 0);
        let d = cfg.hidden_dim;
        let grid = cfg.image_size / cfg.patch_size;
        let encoder = p / "encoder";
        let head = p / "heads";
        let zero_linear = nn::LinearConfig {
            ws_init: Init::Const(0.0),
            bs_init: Some(Init::Const(0.0)),
            ..Default::default()
        };
        let mut heads = nn::seq();
        let head_in = if let Some(r) = cfg.representation_size {
            heads = heads
                .add(nn::linear(&head / "pre_logits", d, r, Default::default()))
                .add_fn(Tensor::tanh);
            r
        } else {
            d
        };
        Self {
            config: cfg,
            patches: nn::conv2d(
                p / "conv_proj",
                3,
                d,
                cfg.patch_size,
                nn::ConvConfig { stride: cfg.patch_size, ..Default::default() },
            ),
            class_token: p.zeros("class_token", &[1, 1, d]),
            position: encoder.var(
                "pos_embedding",
                &[1, grid * grid + 1, d],
                Init::Randn { mean: 0.0, stdev: 0.02 },
            ),
            blocks: (0..cfg.layers)
                .map(|i| {
                    EncoderBlock::new(&(&encoder / "layers" / format!("encoder_layer_{i}")), cfg)
                })
                .collect(),
            encoder_norm: nn::layer_norm(
                &encoder / "ln",
                vec![d],
                nn::LayerNormConfig { eps: 1e-6, ..Default::default() },
            ),
            head: heads.add(nn::linear(&head / "head", head_in, cfg.num_classes, zero_linear)),
        }
    }

    pub fn encode(&self, input: &Tensor, train: bool) -> Tensor {
        let (b, c, h, w) = input.size4().expect("ViT expects NCHW input");
        assert_eq!([c, h, w], [3, self.config.image_size, self.config.image_size]);
        let x = input.apply(&self.patches).flatten(2, 3).transpose(1, 2);
        let x = Tensor::cat(&[self.class_token.expand([b, -1, -1], true), x], 1);
        let mut x = (x + &self.position).dropout(self.config.dropout, train);
        for block in &self.blocks {
            x = block.forward(&x, self.config, train);
        }
        x.apply(&self.encoder_norm)
    }
}

impl ModuleT for VisionTransformer {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.encode(input, train).select(1, 0).apply(&self.head)
    }
}

/// Returns the architecture configuration for a named ViT family. Use the
/// weight preset's crop size as `image_size` for higher-resolution checkpoints.
pub fn vit_config(
    name: &str,
    num_classes: i64,
    image_size: i64,
) -> Option<VisionTransformerConfig> {
    let (patch_size, layers, heads, hidden_dim, mlp_dim) = match name {
        "vit_b_16" => (16, 12, 12, 768, 3072),
        "vit_b_32" => (32, 12, 12, 768, 3072),
        "vit_l_16" => (16, 24, 16, 1024, 4096),
        "vit_l_32" => (32, 24, 16, 1024, 4096),
        "vit_h_14" => (14, 32, 16, 1280, 5120),
        _ => return None,
    };
    Some(VisionTransformerConfig {
        image_size,
        patch_size,
        layers,
        heads,
        hidden_dim,
        mlp_dim,
        dropout: 0.0,
        attention_dropout: 0.0,
        representation_size: None,
        num_classes,
    })
}

macro_rules! variants {
    ($($name:ident),+ $(,)?) => { $(
        pub fn $name(p: &nn::Path<'_>, num_classes: i64) -> VisionTransformer {
            VisionTransformer::new(p, vit_config(stringify!($name), num_classes, 224).unwrap())
        }
    )+ };
}

variants!(vit_b_16, vit_b_32, vit_l_16, vit_l_32, vit_h_14);
