use rth::{Device, Kind, Tensor, fft, linalg, nested, signal, sparse, special};

#[test]
fn operator_namespaces_forward_to_tensor_bindings() -> rth::Result<()> {
    let options = (Kind::Float, Device::Cpu);
    let input = Tensor::from_slice(&[1f32, 2.]);
    assert!(fft::fft(&input, None, -1, "backward").equal(&input.fft_fft(None, -1, "backward")));
    assert!(fft::f_fft(&input, None, 4, "backward").is_err());

    let matrix = Tensor::eye(2, options);
    assert!(linalg::det(&matrix).equal(&Tensor::from(1f32)));
    assert!(special::f_erf(&input)?.equal(&input.special_erf()));

    let coo = sparse::f_sparse_coo_tensor([2, 3], options)?;
    assert!(coo.is_sparse());
    assert_eq!(coo.size(), [2, 3]);

    let ragged = nested::f_nested_tensor(
        &[Tensor::from_slice(&[3f32]), input],
        Kind::Float,
        None,
        Some(Device::Cpu),
        None,
    )?;
    let padded = nested::f_to_padded_tensor(&ragged, 0., None::<&[i64]>)?;
    assert!(padded.equal(&Tensor::from_slice(&[3f32, 0., 1., 2.]).reshape([2, 2])));

    let window = signal::windows::f_hann(4, options)?;
    assert!(window.equal(&signal::hann_window(4, options)));
    Ok(())
}
