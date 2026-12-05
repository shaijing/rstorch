use rth::nn::{self, Loss, Module, ModuleT};
use rth::{Device, Kind, Result, Tensor};

#[test]
fn attention_matches_pytorch_with_combined_masks() -> Result<()> {
    let mut vs = nn::VarStore::new(Device::Cpu);
    vs.set_kind(Kind::Double);
    let layer = nn::multi_head_attention(
        vs.root(),
        4,
        2,
        nn::MultiheadAttentionConfig { batch_first: true, ..Default::default() },
    );
    rth::no_grad(|| {
        let eye = Tensor::eye(4, (Kind::Double, Device::Cpu));
        let mut weights = vs.variables();
        weights.get_mut("in_proj_weight").unwrap().copy_(&eye.repeat([3, 1]));
        weights.get_mut("out_proj.weight").unwrap().copy_(&eye);
    });
    let q = Tensor::from_slice(&[1f64, 0., 0., 1., 0., 1., 1., 0.]).reshape([1, 2, 4]);
    let k =
        Tensor::from_slice(&[1f64, 0., 1., 0., 0., 1., 0., 1., 1., 1., 1., 1.]).reshape([1, 3, 4]);
    let attn = Tensor::from_slice(&[false, true, false, false, false, false]).reshape([2, 3]);
    let padding = Tensor::from_slice(&[false, false, true]).reshape([1, 3]);
    let options = nn::AttentionOptions {
        attn_mask: Some(&attn),
        key_padding_mask: Some(&padding),
        average_attn_weights: false,
        ..Default::default()
    };
    let (output, weights) = layer.try_forward(&q, &k, &k, options, false)?;
    let high = 1. / (1. + (-1. / 2f64.sqrt()).exp());
    let low = 1. - high;
    let expected = Tensor::from_slice(&[1., 0., 1., 0., low, high, high, low]).reshape([1, 2, 4]);
    let expected_weights =
        Tensor::from_slice(&[1., 0., 0., low, high, 0., 1., 0., 0., high, low, 0.])
            .reshape([1, 2, 2, 3]);
    assert!(output.allclose(&expected, 1e-12, 1e-12, false));
    assert!(weights.unwrap().allclose(&expected_weights, 1e-12, 1e-12, false));
    let (fast, weights) = layer.try_forward(
        &q,
        &k,
        &k,
        nn::AttentionOptions { need_weights: false, ..options },
        false,
    )?;
    assert!(fast.allclose(&expected, 1e-12, 1e-12, false));
    assert!(weights.is_none());
    assert!(
        layer
            .try_forward(
                &q,
                &k,
                &k,
                nn::AttentionOptions { attn_mask: Some(&padding), ..options },
                false
            )
            .is_err()
    );
    Ok(())
}

#[test]
fn transformer_matches_pytorch_and_keeps_gradients() -> Result<()> {
    let mut vs = nn::VarStore::new(Device::Cpu);
    vs.set_kind(Kind::Double);
    let config = nn::TransformerConfig {
        layer: nn::TransformerLayerConfig {
            d_model: 4,
            nhead: 2,
            dim_feedforward: 6,
            dropout: 0.,
            activation: nn::TransformerActivation::GELU,
            batch_first: true,
            norm_first: true,
            ..Default::default()
        },
        num_encoder_layers: 1,
        num_decoder_layers: 1,
    };
    let module = nn::transformer(vs.root(), config);
    rth::no_grad(|| {
        for mut param in vs.trainable_variables() {
            let offset = if param.dim() == 1 && param.numel() == 4 { 0.9 } else { 0. };
            let values: Vec<_> =
                (0..param.numel()).map(|i| ((i % 13) as f64 - 6.) * 0.04 + offset).collect();
            param.copy_(&Tensor::from_slice(&values).reshape(param.size()));
        }
    });
    let source =
        Tensor::from_slice(&[1f64, 0., 1., 0., 0., 1., 0., 1., 1., 1., 1., 1.]).reshape([1, 3, 4]);
    let target = Tensor::from_slice(&[1f64, 0., 0., 1., 0., 1., 1., 0.]).reshape([1, 2, 4]);
    let padding = Tensor::from_slice(&[false, false, true]).reshape([1, 3]);
    let output = module.try_forward_t(
        &source,
        &target,
        nn::TransformerMasks {
            source: nn::TransformerMask { key_padding: Some(&padding), ..Default::default() },
            target: nn::TransformerMask { is_causal: true, ..Default::default() },
            memory: nn::TransformerMask { key_padding: Some(&padding), ..Default::default() },
        },
        false,
    )?;
    let expected = Tensor::from_slice(&[
        0.8718203711297369,
        -0.06165701985961424,
        0.2100652083927494,
        1.9369502860123158,
        -0.25260631470143297,
        1.1902115453958062,
        1.6037636491214367,
        0.4018454374427966,
    ])
    .reshape([1, 2, 4]);
    assert!(output.allclose(&expected, 1e-10, 1e-10, false), "{output:?}");
    output.square().sum(Kind::Double).backward();
    assert!(vs.trainable_variables().iter().all(|param| param.grad().defined()));
    Ok(())
}

#[test]
fn layer_wrappers_compose_and_preserve_shapes() {
    let input = Tensor::arange(16, (Kind::Float, Device::Cpu)).reshape([1, 1, 4, 4]);
    let model = nn::seq_t()
        .add(nn::ReLU)
        .add(nn::MaxPool2d::new([2, 2]))
        .add(nn::Dropout { p: 1. })
        .add(nn::Flatten::default());
    let out = model.forward_t(&input, false);
    assert_eq!(out.size(), [1, 4]);
    assert!(out.equal(&Tensor::from_slice(&[5f32, 7., 13., 15.]).reshape([1, 4])));
    assert!(model.forward_t(&input, true).eq(0.).all().int64_value(&[]) != 0);

    let window = nn::Unfold::new([2, 2]);
    let fold = nn::Fold { output_size: [4, 4], window };
    let coverage = fold.forward(&window.forward(&input.ones_like()));
    assert!(fold.forward(&window.forward(&input)).equal(&(input.shallow_clone() * coverage)));
    let configured = nn::Upsample {
        shape: nn::ResizeShape::Scale(vec![2., 2.]),
        mode: nn::InterpolationMode::Nearest,
        align_corners: false,
    };
    assert_eq!(configured.forward(&input).size(), [1, 1, 8, 8]);

    let logits = Tensor::from_slice(&[1f32, 2., 3., 4., 1., 2.]).reshape([2, 3]);
    let targets = Tensor::from_slice(&[2i64, 0]);
    let loss = nn::CrossEntropyLoss::default().forward(&logits, &targets);
    assert!(loss.allclose(&logits.cross_entropy_for_logits(&targets), 1e-6, 1e-7, false));
}

#[test]
fn embedding_bag_and_adaptive_softmax_use_registered_weights() -> Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    let bags = nn::embedding_bag(
        vs.root() / "bags",
        4,
        2,
        nn::EmbeddingBagConfig {
            padding_idx: Some(0),
            include_last_offset: true,
            ..Default::default()
        },
    );
    rth::no_grad(|| {
        bags.ws
            .shallow_clone()
            .copy_(&Tensor::from_slice(&[7f32, 8., 1., 2., 3., 4., 5., 6.]).reshape([4, 2]));
    });
    let indices = Tensor::from_slice(&[0i64, 1, 2, 3]).reshape([2, 2]);
    let output = bags.try_forward(&indices, None, None)?;
    assert!(output.equal(&Tensor::from_slice(&[1f32, 2., 4., 5.]).reshape([2, 2])));
    output.sum(Kind::Float).backward();
    assert!(bags.ws.grad().get(0).equal(&Tensor::zeros([2], (Kind::Float, Device::Cpu))));

    let module = nn::adaptive_log_softmax_with_loss(
        vs.root() / "adaptive",
        8,
        8,
        vec![2, 5],
        Default::default(),
    );
    let input = Tensor::ones([3, 8], (Kind::Float, Device::Cpu));
    let targets = Tensor::from_slice(&[1i64, 3, 7]);
    let full = module.log_prob(&input);
    let selected = module.try_forward(&input, &targets)?;
    assert!(selected.output.allclose(
        &full.gather(1, &targets.unsqueeze(1), false).squeeze_dim(1),
        1e-6,
        1e-7,
        false
    ));
    selected.loss.backward();
    assert!(module.tail[0].0.ws.grad().defined());
    Ok(())
}

#[test]
fn recurrent_cells_and_unpool_handle_unbatched_inputs() -> Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    let cell = nn::rnn_cell(vs.root() / "cell", 2, 2, false, nn::RNNActivation::Tanh);
    rth::no_grad(|| {
        cell.weights.weight_ih.shallow_clone().copy_(&Tensor::eye(2, (Kind::Float, Device::Cpu)));
    });
    let input = Tensor::from_slice(&[0.5f32, -1.]);
    assert!(cell.try_forward(&input, None)?.allclose(&input.tanh(), 1e-6, 1e-7, false));
    let gru = nn::gru_cell(vs.root() / "gru", 2, 3, true);
    assert_eq!(gru.try_forward(&input, None)?.size(), [3]);
    let lstm = nn::lstm_cell(vs.root() / "lstm", 2, 3, true);
    assert_eq!(lstm.try_forward(&input, None)?.c().size(), [3]);
    let rnn = nn::rnn(vs.root() / "rnn", 2, 3, Default::default(), nn::RNNActivation::ReLU);
    assert_eq!(rnn.try_seq_t(&input.unsqueeze(0), None, false)?.0.size(), [1, 3]);

    let input = Tensor::from_slice(&[1f32, 4., 2., 3.]).reshape([1, 4]);
    let (values, indices) = nn::MaxPool1d::new([2]).forward_with_indices(&input);
    let unpooled = nn::MaxUnpool1d::new([2]).try_forward(&values, &indices, None)?;
    assert!(unpooled.equal(&Tensor::from_slice(&[0f32, 4., 0., 3.]).reshape([1, 4])));
    Ok(())
}

#[test]
fn instance_norm_and_new_initializers_respect_kind_and_shape() -> Result<()> {
    let mut vs = nn::VarStore::new(Device::Cpu);
    vs.set_kind(Kind::Double);
    let norm = nn::instance_norm1d(
        vs.root(),
        2,
        nn::InstanceNormConfig { affine: true, track_running_stats: true, ..Default::default() },
    );
    let input = Tensor::from_slice(&[1f64, 2., 3., 2., 4., 6.]).reshape([2, 3]);
    let out = norm.forward_t(&input, true);
    assert!(out.mean_dim(&[1i64][..], false, None).abs().max().double_value(&[]) < 1e-12);
    assert_eq!(norm.forward_t(&input, false).kind(), Kind::Double);
    let trunc = nn::f_init(
        nn::Init::TruncatedNormal { mean: 0., stdev: 1., lo: -0.5, hi: 0.5 },
        &[128],
        Device::Cpu,
        Kind::Double,
    )?;
    assert!(trunc.abs().max().double_value(&[]) <= 0.5);
    let orthogonal =
        nn::f_init(nn::Init::Orthogonal { gain: 1. }, &[2, 3, 4], Device::Cpu, Kind::Double)?;
    assert_eq!(orthogonal.size(), [2, 3, 4]);
    Ok(())
}

#[test]
fn linear_cross_entropy_and_parameter_collections_preserve_training() -> Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    let loss = nn::linear_cross_entropy_loss(
        vs.root() / "loss",
        2,
        3,
        nn::LinearCrossEntropyConfig { out_features: vec![2], ..Default::default() },
    );
    let input = Tensor::from_slice(&[1f32, 2., 3., 4.]).reshape([2, 2]);
    let labels = Tensor::from_slice(&[0i64, 1, 2, 0]).reshape([2, 2]);
    let expected = nn::CrossEntropyLoss::default()
        .forward(&loss.linear.forward(&input).reshape([2, 3, 2]), &labels);
    let actual = loss.forward(&input, &labels);
    assert!(actual.allclose(&expected, 1e-6, 1e-7, false));
    actual.backward();
    assert!(loss.linear.ws.grad().defined());

    let list = nn::ParameterList::new(&(vs.root() / "parameters"), [input])?;
    assert!(list.get(0).unwrap().requires_grad());
    assert!(vs.variables().contains_key("parameters.0"));
    assert!(
        nn::ParameterList::new(&(vs.root() / "parameters"), [Tensor::from_slice(&[1f32])]).is_err()
    );
    Ok(())
}

#[test]
fn lazy_registration_uses_live_var_store_and_builds_once() -> Result<()> {
    let mut vs = nn::VarStore::new(Device::Cpu);
    let lazy = nn::lazy_linear(vs.root() / "linear", 3, Default::default());
    assert!(!lazy.is_initialized());
    assert!(vs.variables().is_empty());
    assert!(lazy.materialize(&Tensor::from(0f64)).is_err());
    vs.set_kind(Kind::Double);
    let input = Tensor::ones([2, 4], (Kind::Double, Device::Cpu));
    lazy.materialize(&input)?;
    assert!(lazy.is_initialized());
    assert_eq!(vs.variables()["linear.weight"].size(), [3, 4]);
    let model = nn::seq_t().add(lazy).add(nn::ReLU);
    assert_eq!(model.forward_t(&input, true).size(), [2, 3]);
    assert_eq!(vs.variables().len(), 2);

    let norm = nn::lazy_batch_norm2d(vs.root() / "norm", Default::default());
    let sample = Tensor::ones([2, 4, 3, 3], (Kind::Double, Device::Cpu));
    assert_eq!(norm.try_forward_t(&sample, true)?.size(), sample.size());
    let conv = nn::lazy_conv_transpose2d(vs.root() / "conv", 2, 3, Default::default());
    assert_eq!(conv.try_forward_t(&sample, false)?.size(), [2, 2, 5, 5]);
    Ok(())
}

#[test]
fn synchronized_batch_norm_matches_concatenated_batch_and_gradient() -> Result<()> {
    let mut vs = nn::VarStore::new(Device::Cpu);
    vs.set_kind(Kind::Double);
    let sync = nn::sync_batch_norm(
        vs.root(),
        2,
        nn::SyncBatchNormConfig { momentum: Some(1.), ..Default::default() },
    );
    let input = Tensor::from_slice(&[1f64, -4., 2., 1., 7., 2., 8., 3.])
        .reshape([4, 2])
        .set_requires_grad(true);
    let reference = input.detach().set_requires_grad(true);
    let reference_output =
        reference.batch_norm(None::<&Tensor>, None, None, None, true, 0.1, 1e-5, false);
    let output =
        sync.try_forward_replicas(&[input.narrow(0, 0, 1), input.narrow(0, 1, 3)], true)?;
    let output = Tensor::cat(&output, 0);
    assert!(output.allclose(&reference_output, 1e-12, 1e-12, false));
    assert!(sync.running_mean.as_ref().unwrap().allclose(
        &Tensor::from_slice(&[4.5f64, 0.5]),
        1e-12,
        1e-12,
        false
    ));
    let factor = Tensor::arange(8, (Kind::Double, Device::Cpu)).reshape([4, 2]);
    (&output * &factor).sum(Kind::Double).backward();
    (&reference_output * &factor).sum(Kind::Double).backward();
    assert!(input.grad().allclose(&reference.grad(), 1e-12, 1e-12, false));
    assert_eq!(sync.num_batches_tracked.as_ref().unwrap().int64_value(&[]), 1);
    Ok(())
}

#[test]
fn rust_hooks_replace_values_and_scope_gradient_edges() -> Result<()> {
    use nn::ModuleHooksExt;
    let x = Tensor::from(2f64).set_requires_grad(true);
    let mut module = nn::func(|x| x.shallow_clone()).with_hooks();
    let hook = module.add_pre_hook(|_, x, train| train.then(|| x + 1.));
    module.add_post_hook(|_, _, output, train| train.then(|| output * 2.));
    let grad = module.add_gradient_hook(|grad| Some(grad * 3.));
    let first = module.try_forward_t(&x, true)?;
    assert_eq!(first.double_value(&[]), 6.);
    assert!(module.remove_hook(hook));
    assert!(module.remove_hook(grad));
    let second = module.try_forward_t(&x, false)?;
    (first + second).backward();
    assert_eq!(x.grad().double_value(&[]), 7.);
    Ok(())
}

#[test]
fn chunked_linear_cross_entropy_matches_dense_forward_and_gradients() -> Result<()> {
    use rth::Reduction;
    use std::num::NonZeroUsize;
    for soft in [false, true] {
        for bias in [false, true] {
            for reduction in [Reduction::Mean, Reduction::Sum, Reduction::None] {
                let mut vs = nn::VarStore::new(Device::Cpu);
                vs.set_kind(Kind::Double);
                let config = || nn::LinearCrossEntropyConfig {
                    out_features: vec![2],
                    bias,
                    loss: nn::CrossEntropyLoss {
                        weight: Some(Tensor::from_slice(&[0.5f64, 1., 2.]).set_requires_grad(soft)),
                        reduction,
                        label_smoothing: 0.13,
                        ..Default::default()
                    },
                };
                let mut dense = nn::linear_cross_entropy_loss(vs.root() / "dense", 4, 3, config());
                let mut chunked =
                    nn::linear_cross_entropy_loss(vs.root() / "chunked", 4, 3, config())
                        .with_chunk_size(NonZeroUsize::new(2).unwrap());
                rth::no_grad(|| {
                    chunked.linear.ws.copy_(&dense.linear.ws);
                    if let (Some(c), Some(d)) = (&mut chunked.linear.bs, &mut dense.linear.bs) {
                        c.copy_(d);
                    }
                });
                let input = (Tensor::arange(20, (Kind::Double, Device::Cpu)).reshape([5, 4]) / 10.)
                    .set_requires_grad(true);
                let copy = input.detach().set_requires_grad(true);
                let target = if soft {
                    Tensor::full([5, 3, 2], 1. / 3., (Kind::Double, Device::Cpu))
                        .set_requires_grad(true)
                } else {
                    Tensor::from_slice(&[0i64, 1, 2, 0, -100, 1, 1, 0, 1, 2]).reshape([5, 2])
                };
                let target_copy = target.detach().set_requires_grad(soft);
                let expected = dense.try_forward(&input, &target)?;
                let actual = chunked.try_forward(&copy, &target_copy)?;
                assert!(
                    actual.allclose(&expected, 1e-10, 1e-10, false),
                    "soft={soft} bias={bias} reduction={reduction:?}"
                );
                let upstream = if reduction == Reduction::None {
                    Tensor::arange(10, (Kind::Double, Device::Cpu)).reshape([5, 2]) * 0.3
                } else {
                    Tensor::from(0.7f64)
                };
                (&expected * &upstream).sum(Kind::Double).f_backward()?;
                (&actual * &upstream).sum(Kind::Double).f_backward()?;
                assert!(copy.grad().allclose(&input.grad(), 1e-10, 1e-10, false));
                assert!(chunked.linear.ws.grad().allclose(
                    &dense.linear.ws.grad(),
                    1e-10,
                    1e-10,
                    false
                ));
                if let (Some(a), Some(b)) = (&chunked.linear.bs, &dense.linear.bs) {
                    assert!(a.grad().allclose(&b.grad(), 1e-10, 1e-10, false));
                }
                if soft {
                    assert!(target_copy.grad().allclose(&target.grad(), 1e-10, 1e-10, false));
                    assert!(chunked.loss.weight.unwrap().grad().allclose(
                        &dense.loss.weight.unwrap().grad(),
                        1e-10,
                        1e-10,
                        false
                    ));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn sync_batch_norm_all_reduce_adapter_participates_in_backward() -> Result<()> {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[derive(Debug)]
    struct Transport(Arc<AtomicUsize>);
    impl nn::SyncBatchNormAllReduce for Transport {
        fn all_reduce_sum(&self, x: &Tensor) -> Result<Tensor> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(x.shallow_clone())
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let vs = nn::VarStore::new(Device::Cpu);
    let norm = nn::sync_batch_norm(vs.root(), 2, Default::default())
        .with_all_reduce(Transport(Arc::clone(&calls)));
    let input =
        Tensor::from_slice(&[1f32, 2., 3., 0., 7., 5.]).reshape([3, 2]).set_requires_grad(true);
    let output = norm.try_forward_t(&input, true)?;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    output.square().sum(Kind::Float).f_backward()?;
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    assert!(input.grad().defined());
    let _ = norm.try_forward_t(&input, false)?;
    assert_eq!(calls.load(Ordering::SeqCst), 4);
    Ok(())
}

#[test]
fn borrowed_gradient_hooks_can_observe_keep_and_replace() -> Result<()> {
    use nn::ModuleHooksExt;
    use std::sync::{Arc, Mutex};

    let seen = Arc::new(Mutex::new(Vec::new()));
    let calls = Arc::clone(&seen);
    let input = Tensor::from_slice(&[2f64, 3.]).set_requires_grad(true);
    let mut module = nn::func(|x| x * 2.).with_hooks();
    let observer = module.add_borrowed_gradient_hook(move |grad| {
        assert_eq!(grad.size()?, [2]);
        assert_eq!(grad.kind()?, Kind::Double);
        assert_eq!(grad.device()?, Device::Cpu);
        calls.lock().unwrap().push(grad.double_value(&[0])?);
        Ok(None)
    });
    let replace = module.add_borrowed_gradient_hook(|grad| Ok(Some(grad.shallow_clone()? * 3.)));
    let first = module.try_forward_t(&input, false)?;
    assert!(module.remove_hook(observer));
    assert!(module.remove_hook(replace));
    let second = module.try_forward_t(&input, false)?;
    (first + second).sum(Kind::Double).f_backward()?;
    assert_eq!(*seen.lock().unwrap(), [1.0]);
    assert!(input.grad().equal(&Tensor::from_slice(&[8f64, 8.])));
    Ok(())
}

#[test]
fn borrowed_gradient_hook_errors_reach_backward() -> Result<()> {
    use nn::ModuleHooksExt;
    let input = Tensor::from(2f64).set_requires_grad(true);
    let mut module = nn::func(|x| x.shallow_clone()).with_hooks();
    module.add_borrowed_gradient_hook(|_| Err(rth::RthError::Torch("hook error".into())));
    let output = module.try_forward_t(&input, false)?;
    assert!(output.f_backward().unwrap_err().to_string().contains("Rust gradient hook failed"));
    Ok(())
}
