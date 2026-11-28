//! Pairwise tensor distances and similarities.

use crate::Tensor;

#[derive(Debug, Clone, Copy)]
pub struct CosineSimilarity {
    pub dim: i64,
    pub eps: f64,
}

impl Default for CosineSimilarity {
    fn default() -> Self {
        Self { dim: 1, eps: 1e-8 }
    }
}

impl CosineSimilarity {
    pub fn forward(&self, x: &Tensor, y: &Tensor) -> Tensor {
        Tensor::cosine_similarity(x, y, self.dim, self.eps)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PairwiseDistance {
    pub p: f64,
    pub eps: f64,
    pub keepdim: bool,
}

impl Default for PairwiseDistance {
    fn default() -> Self {
        Self { p: 2., eps: 1e-6, keepdim: false }
    }
}

impl PairwiseDistance {
    pub fn forward(&self, x: &Tensor, y: &Tensor) -> Tensor {
        Tensor::pairwise_distance(x, y, self.p, self.eps, self.keepdim)
    }
}
