use rth::nn::utils::rnn::{
    PackOptions, PaddingSide, invert_permutation, pack_padded_sequence,
    pack_padded_sequence_tensor, pack_sequence, pad_packed_sequence, pad_sequence, unpack_sequence,
    unpad_sequence,
};
use rth::nn::{self, GRUState, LSTMState, PackedRNN, RNN, RNNActivation, RNNConfig};
use rth::{Device, Kind, Result, Tensor};

const UNSORTED_BATCH_FIRST: PackOptions = PackOptions { batch_first: true, enforce_sorted: false };

#[test]
fn pack_and_pad_restore_order_and_preserve_autograd() -> Result<()> {
    // The same unsorted batch used in PyTorch's pad_packed_sequence example.
    let input = Tensor::from_slice(&[1f32, 2., 0., 3., 0., 0., 4., 5., 6.])
        .reshape([3, 3])
        .set_requires_grad(true);
    let lengths = Tensor::from_slice(&[2i64, 1, 3]);
    let packed = pack_padded_sequence_tensor(&input, &lengths, UNSORTED_BATCH_FIRST)?;
    assert!(packed.data().equal(&Tensor::from_slice(&[4f32, 1., 3., 5., 2., 6.])));
    assert!(packed.batch_sizes()?.equal(&Tensor::from_slice(&[3i64, 2, 1])));
    assert!(packed.sorted_indices()?.unwrap().equal(&Tensor::from_slice(&[2i64, 0, 1])));
    assert!(packed.unsorted_indices()?.unwrap().equal(&Tensor::from_slice(&[1i64, 2, 0])));
    let _ = packed.batch_sizes()?.fill_(99);
    let _ = packed.unsorted_indices()?.unwrap().fill_(0);
    let (padded, restored) = pad_packed_sequence(&packed, true, -1., Some(4))?;
    assert!(restored.equal(&lengths));
    assert!(
        padded.equal(
            &Tensor::from_slice(&[1f32, 2., -1., -1., 3., -1., -1., -1., 4., 5., 6., -1.])
                .reshape([3, 4])
        )
    );
    padded.sum(Kind::Float).f_backward()?;
    assert!(
        input
            .grad()
            .equal(&Tensor::from_slice(&[1f32, 1., 0., 1., 0., 0., 1., 1., 1.]).reshape([3, 3]))
    );
    assert!(pad_packed_sequence(&packed, true, 0., Some(2)).is_err());
    assert!(
        pack_padded_sequence(
            &input,
            &[1, 3, 3],
            PackOptions { enforce_sorted: true, ..UNSORTED_BATCH_FIRST }
        )
        .is_err()
    );
    assert!(pack_padded_sequence(&input, &[1, 0, 3], UNSORTED_BATCH_FIRST).is_err());
    assert!(pack_padded_sequence(&input, &[1, 4, 3], UNSORTED_BATCH_FIRST).is_err());
    assert!(invert_permutation(&Tensor::from_slice(&[0i64, 0])).is_err());

    let moved = packed.with_data(packed.data().unsqueeze(-1))?;
    assert_eq!(pad_packed_sequence(&moved, false, 0., None)?.0.size(), [3, 3, 1]);
    assert!(packed.with_data(Tensor::zeros([5], (Kind::Float, Device::Cpu))).is_err());
    Ok(())
}

#[test]
fn sequence_helpers_support_left_padding_and_stable_sorting() -> Result<()> {
    let rows =
        [Tensor::from_slice(&[1i64]), Tensor::from_slice(&[2i64, 3]), Tensor::from_slice(&[4i64])];
    let padded = pad_sequence(&rows, false, -1., PaddingSide::Left)?;
    assert!(padded.equal(&Tensor::from_slice(&[-1i64, 2, -1, 1, 3, 4]).reshape([2, 3])));
    for (actual, expected) in
        unpad_sequence(&padded, &[1, 2, 1], false, PaddingSide::Left)?.iter().zip(&rows)
    {
        assert!(actual.equal(expected));
    }
    let packed = pack_sequence(&rows, false)?;
    assert!(packed.sorted_indices()?.unwrap().equal(&Tensor::from_slice(&[1i64, 0, 2])));
    for (actual, expected) in unpack_sequence(&packed)?.iter().zip(&rows) {
        assert!(actual.equal(expected));
    }
    let sorted = pack_sequence(&[&rows[1], &rows[0], &rows[2]], true)?;
    assert!(sorted.sorted_indices()?.is_none());
    assert!(sorted.unsorted_indices()?.is_none());
    Ok(())
}

fn config() -> RNNConfig {
    RNNConfig {
        w_ih_init: nn::Init::Const(0.2),
        w_hh_init: nn::Init::Const(0.1),
        num_layers: 2,
        bidirectional: true,
        ..Default::default()
    }
}

fn lstm_packed(device: Device) -> Result<()> {
    let store = nn::VarStore::new(device);
    let layer = nn::lstm(store.root(), 1, 2, config());
    let input = Tensor::from_slice(&[1f32, 2., 0., 3., 0., 0., 4., 5., 6.])
        .reshape([3, 3, 1])
        .to_device(device)
        .set_requires_grad(true);
    let lengths = [2, 1, 3];
    let packed = pack_padded_sequence(&input, &lengths, UNSORTED_BATCH_FIRST)?;
    assert_eq!(packed.batch_sizes()?.device(), Device::Cpu);
    assert_eq!(packed.sorted_indices()?.unwrap().device(), device);
    let h = Tensor::arange(24, (Kind::Float, device)).reshape([4, 3, 2]) / 10.;
    let c = &h * 2.;
    let (output, state) =
        layer.seq_packed_init(&packed, &LSTMState((h.shallow_clone(), c.shallow_clone())))?;
    let rows = unpack_sequence(&output)?;
    // cuDNN selects different kernels for packed and dense calls.
    let (rtol, atol) = if device.is_cuda() { (1e-4, 1e-5) } else { (1e-5, 1e-6) };
    for (index, (&length, actual)) in lengths.iter().zip(rows).enumerate() {
        let index = index as i64;
        let row = input.narrow(0, index, 1).narrow(1, 0, length);
        let (expected, individual) = layer.seq_init(
            &row,
            &LSTMState((h.narrow(1, index, 1).contiguous(), c.narrow(1, index, 1).contiguous())),
        );
        assert!(actual.allclose(&expected.squeeze_dim(0), rtol, atol, false));
        assert!(state.h().narrow(1, index, 1).allclose(&individual.h(), rtol, atol, false));
        assert!(state.c().narrow(1, index, 1).allclose(&individual.c(), rtol, atol, false));
    }
    output.data().sum(Kind::Float).f_backward()?;
    assert_eq!(input.grad().double_value(&[1, 2, 0]), 0.);
    assert!(input.grad().double_value(&[1, 0, 0]).abs() > 0.);
    Ok(())
}

#[test]
fn packed_lstm_preserves_bidirectional_hidden_and_cell_order() -> Result<()> {
    lstm_packed(Device::Cpu)
}

#[cfg(feature = "cuda-tests")]
#[test]
fn packed_lstm_cuda_keeps_sizes_on_cpu() -> Result<()> {
    lstm_packed(Device::Cuda(0))
}

#[test]
fn packed_gru_and_elman_match_individual_sequences() -> Result<()> {
    let store = nn::VarStore::new(Device::Cpu);
    let gru = nn::gru(store.root() / "gru", 1, 2, config());
    let rows = [
        Tensor::from_slice(&[1f32, 2.]).reshape([2, 1]),
        Tensor::from_slice(&[3f32, 4., 5.]).reshape([3, 1]),
    ];
    let packed = pack_sequence(&rows, false)?;
    let h = Tensor::arange(16, (Kind::Float, Device::Cpu)).reshape([4, 2, 2]) / 10.;
    let (output, state) = gru.seq_packed_init(&packed, &GRUState(h.shallow_clone()))?;
    for (index, (row, actual)) in rows.iter().zip(unpack_sequence(&output)?).enumerate() {
        let index = index as i64;
        let (expected, individual) =
            gru.seq_init(&row.unsqueeze(0), &GRUState(h.narrow(1, index, 1)));
        assert!(actual.allclose(&expected.squeeze_dim(0), 1e-5, 1e-6, false));
        assert!(state.value().narrow(1, index, 1).allclose(&individual.value(), 1e-5, 1e-6, false));
    }
    assert!(gru.seq_packed_init(&packed, &gru.zero_state(1)).is_err());
    for activation in [RNNActivation::Tanh, RNNActivation::ReLU] {
        let rnn = nn::rnn(store.root() / "rnn", 1, 2, config(), activation);
        let (output, state) = rnn.seq_packed(&packed)?;
        for (index, (row, actual)) in rows.iter().zip(unpack_sequence(&output)?).enumerate() {
            let (expected, individual) = rnn.seq(&row.unsqueeze(0));
            assert!(actual.allclose(&expected.squeeze_dim(0), 1e-5, 1e-6, false));
            assert!(state.narrow(1, index as i64, 1).allclose(&individual, 1e-5, 1e-6, false));
        }
    }
    Ok(())
}
