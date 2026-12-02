//! Train/evaluation-aware dropout layers.

use super::ModuleT;
use crate::Tensor;

macro_rules! dropout_layer {
    ($name:ident, $forward:expr) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            pub p: f64,
        }

        impl Default for $name {
            fn default() -> Self {
                Self { p: 0.5 }
            }
        }

        impl ModuleT for $name {
            fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
                ($forward)(xs, self.p, train)
            }
        }
    };
}

dropout_layer!(Dropout, Tensor::dropout);
dropout_layer!(AlphaDropout, Tensor::alpha_dropout);
dropout_layer!(FeatureAlphaDropout, Tensor::feature_alpha_dropout);

fn channel_dropout(xs: &Tensor, p: f64, train: bool, spatial_dims: usize) -> Tensor {
    let rank = xs.dim();
    // Dropout2d retains PyTorch's historical interpretation of (N, C, L).
    if rank == spatial_dims + 1 && spatial_dims != 2 {
        xs.unsqueeze(0).feature_dropout(p, train).squeeze_dim(0)
    } else {
        assert!(
            rank == spatial_dims + 2 || (spatial_dims == 2 && rank == 3),
            "invalid input rank for channel dropout"
        );
        xs.feature_dropout(p, train)
    }
}

dropout_layer!(Dropout1d, |xs, p, train| channel_dropout(xs, p, train, 1));
dropout_layer!(Dropout2d, |xs, p, train| channel_dropout(xs, p, train, 2));
dropout_layer!(Dropout3d, |xs, p, train| channel_dropout(xs, p, train, 3));
