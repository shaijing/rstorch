//! Adaptive softmax for large output vocabularies.

use super::{linear, Linear, LinearConfig, Module};
use crate::{
    nn::{Init, Path},
    Kind, Result, RthError, Tensor,
};
use std::borrow::Borrow;

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveLogSoftmaxConfig {
    pub div_value: f64,
    pub head_bias: bool,
}

impl Default for AdaptiveLogSoftmaxConfig {
    fn default() -> Self {
        Self { div_value: 4., head_bias: false }
    }
}

#[derive(Debug)]
pub struct AdaptiveLogSoftmaxOutput {
    pub output: Tensor,
    pub loss: Tensor,
}

#[derive(Debug)]
pub struct AdaptiveLogSoftmaxWithLoss {
    pub head: Linear,
    pub tail: Vec<(Linear, Linear)>,
    cutoffs: Vec<i64>,
    in_features: i64,
    n_classes: i64,
}

pub fn adaptive_log_softmax_with_loss<'a>(
    vs: impl Borrow<Path<'a>>,
    in_features: i64,
    n_classes: i64,
    mut cutoffs: Vec<i64>,
    config: AdaptiveLogSoftmaxConfig,
) -> AdaptiveLogSoftmaxWithLoss {
    assert!(
        in_features > 0 && config.div_value.is_finite() && config.div_value > 0.,
        "invalid adaptive softmax input size or division factor"
    );
    assert!(
        !cutoffs.is_empty()
            && cutoffs[0] > 0
            && cutoffs.last().unwrap() < &n_classes
            && cutoffs.windows(2).all(|pair| pair[0] < pair[1]),
        "invalid adaptive softmax cutoffs"
    );
    let vs = vs.borrow();
    let classifier = |vs, input: i64, output, bias| {
        let bound = if input == 0 { 0. } else { (input as f64).sqrt().recip() };
        linear(
            vs,
            input,
            output,
            LinearConfig { bias, ws_init: Init::Uniform { lo: -bound, up: bound }, bs_init: None },
        )
    };
    let head =
        classifier(vs / "head", in_features, cutoffs[0] + cutoffs.len() as i64, config.head_bias);
    cutoffs.push(n_classes);
    let tail = cutoffs
        .windows(2)
        .enumerate()
        .map(|(index, pair)| {
            let hidden = (in_features as f64 / config.div_value.powf((index + 1) as f64)) as i64;
            let path = (vs / "tail").sub(index);
            (
                classifier(&path / "0", in_features, hidden, false),
                classifier(&path / "1", hidden, pair[1] - pair[0], false),
            )
        })
        .collect();
    AdaptiveLogSoftmaxWithLoss { head, tail, cutoffs, in_features, n_classes }
}

impl AdaptiveLogSoftmaxWithLoss {
    /// Evaluates the head and only the tail clusters needed by the targets.
    pub fn try_forward(&self, input: &Tensor, target: &Tensor) -> Result<AdaptiveLogSoftmaxOutput> {
        let unbatched = target.dim() == 0;
        let (input, target) = if unbatched && input.dim() == 1 {
            (input.f_unsqueeze(0)?, target.f_unsqueeze(0)?)
        } else if input.dim() == 2 && target.dim() == 1 {
            (input.shallow_clone(), target.shallow_clone())
        } else {
            return Err(RthError::Shape(
                "adaptive softmax input and target ranks do not match".into(),
            ));
        };
        let (batch, features) = input.size2()?;
        if target.size() != [batch]
            || features != self.in_features
            || target.device() != input.device()
        {
            return Err(RthError::Shape(
                "adaptive softmax input and target shapes or devices differ".into(),
            ));
        }
        if target.f_kind()? != Kind::Int64 {
            return Err(RthError::Kind("adaptive softmax requires Int64 targets".into()));
        }
        if (target.lt(0).logical_or(&target.ge(self.n_classes))).any().int64_value(&[]) != 0 {
            return Err(RthError::Shape(
                "adaptive softmax target is outside the class range".into(),
            ));
        }

        let shortlist = self.cutoffs[0];
        let mut head_indices = target.f_clamp_max(shortlist - 1)?;
        let mut output = Tensor::f_zeros([batch], (input.f_kind()?, input.device()))?;
        for (index, (pair, (first, second))) in self.cutoffs.windows(2).zip(&self.tail).enumerate()
        {
            let rows = target
                .ge(pair[0])
                .logical_and(&target.lt(pair[1]))
                .f_nonzero()?
                .f_squeeze_dim(1)?;
            if rows.numel() == 0 {
                continue;
            }
            let local_targets =
                target.f_index_select(0, &rows)?.f_sub_scalar(pair[0])?.f_unsqueeze(1)?;
            let cluster = second.forward(&first.forward(&input.f_index_select(0, &rows)?));
            let local = cluster
                .f_log_softmax(1, None)?
                .f_gather(1, &local_targets, false)?
                .f_squeeze_dim(1)?;
            let _ = output.f_index_copy_(0, &rows, &local)?;
            let _ = head_indices.f_index_fill_(0, &rows, shortlist + index as i64)?;
        }
        let head = self.head.forward(&input).f_log_softmax(1, None)?;
        let output = output
            .f_add(&head.f_gather(1, &head_indices.f_unsqueeze(1)?, false)?.f_squeeze_dim(1)?)?;
        let loss = output.f_neg()?.f_mean(None)?;
        let output = if unbatched { output.f_squeeze_dim(0)? } else { output };
        Ok(AdaptiveLogSoftmaxOutput { output, loss })
    }

    pub fn log_prob(&self, input: &Tensor) -> Tensor {
        let head = self.head.forward(input).log_softmax(1, None);
        let shortlist = self.cutoffs[0];
        let mut chunks = vec![head.narrow(1, 0, shortlist)];
        for (index, (first, second)) in self.tail.iter().enumerate() {
            let cluster = second.forward(&first.forward(input)).log_softmax(1, None);
            chunks.push(cluster + head.narrow(1, shortlist + index as i64, 1));
        }
        Tensor::cat(&chunks, 1)
    }

    pub fn predict(&self, input: &Tensor) -> Tensor {
        self.log_prob(input).argmax(1, false)
    }
}
