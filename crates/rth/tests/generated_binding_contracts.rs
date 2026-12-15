use rth::{Device, Generator, Kind, Tensor};

#[test]
fn generated_scalar_return_has_independent_ownership() -> rth::Result<()> {
    let input = Tensor::from(42i64);
    let scalar = input.f_item()?;
    assert_eq!(input.f_internal_local_scalar_dense()?.to_int()?, 42);
    drop(input);
    assert_eq!(scalar.to_int()?, 42);
    assert_eq!(Tensor::from(1.25f64).f_item()?.to_float()?, 1.25);
    assert!(Tensor::from_slice(&[1i64, 2]).f_item().is_err());
    Ok(())
}

#[test]
fn generated_call_uses_the_expected_add_overload_and_tensor_options() -> rth::Result<()> {
    let left = Tensor::f_zeros([2], (Kind::Int64, Device::Cpu))?;
    let right = Tensor::from_slice(&[2i64, 3]);
    assert!(left.f_add(&right)?.equal(&right));
    assert!(left.f_add_tensor_with_alpha(&right, 1i64)?.equal(&left.f_add(&right)?));
    let scaled = left.f_add_tensor_with_alpha(&right, 3i64)?;
    assert!(scaled.equal(&Tensor::from_slice(&[6i64, 9])));
    let mut out = Tensor::zeros_like(&left);
    let result = left.f_add_out(&mut out, &right)?;
    assert!(out.equal(&right));
    assert!(result.equal(&out));
    Ok(())
}

#[test]
fn factory_generator_overloads_select_default_and_explicit_rngs() -> rth::Result<()> {
    let options = (Kind::Int64, Device::Cpu);
    let default = Tensor::f_randperm(32, options)?;
    assert_eq!(default.size(), [32]);
    assert_eq!(default.kind(), Kind::Int64);

    let first = Generator::new(Device::Cpu, 123)?;
    let replay = Generator::new(Device::Cpu, 123)?;
    let other = Generator::new(Device::Cpu, 987)?;
    let sampled = Tensor::f_randperm_generator(32, Some(&first), options)?;
    assert!(sampled.equal(&Tensor::f_randperm_generator(32, Some(&replay), options)?));
    assert!(!sampled.equal(&Tensor::f_randperm_generator(32, Some(&other), options)?));
    Ok(())
}

#[test]
fn view_and_foreach_preserve_alias_and_output_handoff() -> rth::Result<()> {
    let original = Tensor::from_slice(&[1i64, 2]);
    let mut view = original.f_view_([2])?;
    let _ = view.f_fill_(5i64)?;
    assert!(original.equal(&Tensor::from_slice(&[5i64, 5])));

    let inputs = [original];
    let mut out = [Tensor::zeros_like(&inputs[0])];
    Tensor::f_internal_foreach_add_list_out(&mut out, &inputs, &inputs, 1)?;
    assert!(out[0].equal(&Tensor::from_slice(&[10i64, 10])));
    Ok(())
}

#[test]
fn mixed_return_error_is_reported_before_rust_adopts_handles() {
    let input = [Tensor::from_slice(&[1f32, 2.])];
    let found_inf = Tensor::from(0f32);
    let invalid_scale = Tensor::ones([2], (Kind::Float, Device::Cpu));
    assert!(
        Tensor::f_internal_amp_foreach_non_finite_check_and_unscale(
            &input,
            &found_inf,
            &invalid_scale,
        )
        .is_err()
    );
}

#[test]
fn generated_numel_covers_scalar_empty_and_noncontiguous_tensors() -> rth::Result<()> {
    let scalar = Tensor::from(1i64);
    let empty = Tensor::zeros([2, 0, 3], (Kind::Int64, Device::Cpu));
    let transposed = Tensor::zeros([2, 3], (Kind::Int64, Device::Cpu)).transpose(0, 1);
    assert!(!transposed.is_contiguous());

    for (tensor, expected) in [(&scalar, 1usize), (&empty, 0), (&transposed, 6)] {
        assert_eq!(tensor.f_numel()?, expected);
        assert_eq!(tensor.numel(), expected);
    }
    Ok(())
}

#[test]
fn generated_dim_and_is_contiguous_preserve_tensor_methods() -> rth::Result<()> {
    let scalar = Tensor::from(1i64);
    let dense = Tensor::zeros([2, 3], (Kind::Int64, Device::Cpu));
    let transposed = dense.transpose(0, 1);

    assert_eq!(scalar.dim(), 0);
    assert_eq!(dense.f_dim()?, 2);
    assert_eq!(transposed.dim(), 2);
    assert!(scalar.is_contiguous());
    assert!(dense.f_is_contiguous()?);
    assert!(!transposed.is_contiguous());
    Ok(())
}

#[test]
fn generated_clone_and_dimension_rules_keep_legacy_apis() -> rth::Result<()> {
    let input = Tensor::arange(6, (Kind::Int64, Device::Cpu)).view([2, 3]).transpose(0, 1);
    assert_eq!(input.f_size_at(-1)?, input.size()[1]);
    assert_eq!(input.f_stride_at(0)?, input.stride()[0]);
    assert!(input.f_size_at(2).is_err());

    let mut copy = input.f_clone_tensor()?;
    assert!(copy.equal(&input));
    let _ = copy.f_fill_(9)?;
    assert!(!copy.equal(&input));

    let mut out = Tensor::zeros_like(&input);
    assert!(input.f_clone(&mut out)?.equal(&input));
    assert!(out.equal(&input));
    Ok(())
}

#[test]
fn generated_out_rules_pass_required_cpp_arguments() -> rth::Result<()> {
    let mut range = Tensor::zeros([3], (Kind::Int64, Device::Cpu));
    assert!(Tensor::f_arange_out(&mut range, 3i64)?.equal(&Tensor::from_slice(&[0i64, 1, 2])));
    assert!(
        Tensor::f_arange_start_out(&mut range, 2i64, 8, 2)?
            .equal(&Tensor::from_slice(&[2i64, 4, 6]))
    );
    assert!(range.equal(&Tensor::from_slice(&[2i64, 4, 6])));

    let probabilities = Tensor::full([32], 0.5, (Kind::Float, Device::Cpu));
    let mut out = probabilities.zeros_like();
    let first = Generator::new(Device::Cpu, 23)?;
    let replay = Generator::new(Device::Cpu, 23)?;
    let result = probabilities.f_bernoulli_out(&mut out, Some(&first))?;
    assert!(result.equal(&probabilities.f_bernoulli_with_generator(Some(&replay))?));
    assert!(out.equal(&result));
    let default = probabilities.f_bernoulli_out(&mut out, None)?;
    assert!(default.equal(&out));

    let scores = Tensor::from_slice(&[0.5f32, 1., 2., 2., 1., 0.5]).view([2, 3]);
    let targets = Tensor::from_slice(&[0i64, 2]);
    let weights = Tensor::from_slice(&[0.5f32, 1., 1.5]);
    let expected =
        scores.f_multi_margin_loss(&targets, 2i64, 3, Some(&weights), rth::Reduction::None)?;
    let mut out = expected.zeros_like();
    let result = scores.f_multi_margin_loss_out(
        &mut out,
        &targets,
        2i64,
        3,
        Some(&weights),
        rth::Reduction::None,
    )?;
    assert!(expected.equal(&result));
    assert!(expected.equal(&out));
    Ok(())
}
