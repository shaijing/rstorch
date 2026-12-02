//! Recurrent Neural Networks
use crate::{nn::utils::PackedSequence, Result, RthError, Tensor};
use std::borrow::Borrow;

/// Trait for Recurrent Neural Networks.
#[allow(clippy::upper_case_acronyms)]
pub trait RNN {
    type State;

    /// A zero state from which the recurrent network is usually initialized.
    fn zero_state(&self, batch_dim: i64) -> Self::State;

    /// Applies a single step of the recurrent network.
    ///
    /// The input should have dimensions [batch_size, features].
    fn step(&self, input: &Tensor, state: &Self::State) -> Self::State;

    /// Applies multiple steps of the recurrent network.
    ///
    /// The input should have dimensions [batch_size, seq_len, features].
    /// The initial state is the result of applying zero_state.
    fn seq(&self, input: &Tensor) -> (Tensor, Self::State) {
        let batch_dim = input.size()[0];
        let state = self.zero_state(batch_dim);
        self.seq_init(input, &state)
    }

    /// Applies multiple steps of the recurrent network.
    ///
    /// The input should have dimensions [batch_size, seq_len, features].
    fn seq_init(&self, input: &Tensor, state: &Self::State) -> (Tensor, Self::State);
}

/// Recurrent layers that accept a packed variable-length batch.
///
/// Hidden and cell states use the caller's original batch order, regardless of
/// the input's internal sort order or the layer's dense `batch_first` setting.
pub trait PackedRNN: RNN {
    fn seq_packed(&self, input: &PackedSequence) -> Result<(PackedSequence, Self::State)> {
        self.seq_packed_init(input, &self.zero_state(input.batch_size()))
    }

    fn seq_packed_init(
        &self,
        input: &PackedSequence,
        state: &Self::State,
    ) -> Result<(PackedSequence, Self::State)>;
}

fn packed_state(
    input: &PackedSequence,
    state: &Tensor,
    hidden_dim: i64,
    config: RNNConfig,
) -> Result<Tensor> {
    let directions = if config.bidirectional { 2 } else { 1 };
    if !state.defined()
        || state.size() != [config.num_layers * directions, input.batch_size(), hidden_dim]
    {
        return Err(RthError::Shape("invalid initial state shape for packed RNN".into()));
    }
    input.sort_batch(state, 1)?.f_contiguous()
}

fn packed_input<'a>(
    input: &'a PackedSequence,
    weights: &[Tensor],
) -> Result<(&'a Tensor, &'a Tensor)> {
    let (data, sizes) = input.kernel_input()?;
    if data.dim() != 2 || data.size()[1] != weights[0].size()[1] {
        return Err(RthError::Shape("packed RNN expects [rows, input_features]".into()));
    }
    Ok((data, sizes))
}

/// The state for a LSTM network, this contains two tensors.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug)]
pub struct LSTMState(pub (Tensor, Tensor));

impl LSTMState {
    /// The hidden state vector, which is also the output of the LSTM.
    pub fn h(&self) -> Tensor {
        (self.0).0.shallow_clone()
    }

    /// The cell state vector.
    pub fn c(&self) -> Tensor {
        (self.0).1.shallow_clone()
    }
}

// The GRU and LSTM layers share the same config.
/// Configuration for the GRU and LSTM layers.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug, Clone, Copy)]
pub struct RNNConfig {
    pub has_biases: bool,
    pub num_layers: i64,
    pub dropout: f64,
    pub train: bool,
    pub bidirectional: bool,
    pub batch_first: bool,
    pub w_ih_init: crate::nn::Init,
    pub w_hh_init: crate::nn::Init,
    pub b_ih_init: Option<crate::nn::Init>,
    pub b_hh_init: Option<crate::nn::Init>,
}

impl Default for RNNConfig {
    fn default() -> Self {
        RNNConfig {
            has_biases: true,
            num_layers: 1,
            dropout: 0.,
            train: true,
            bidirectional: false,
            batch_first: true,
            w_ih_init: crate::nn::init::DEFAULT_KAIMING_UNIFORM,
            w_hh_init: crate::nn::init::DEFAULT_KAIMING_UNIFORM,
            b_ih_init: Some(crate::nn::Init::Const(0.)),
            b_hh_init: Some(crate::nn::Init::Const(0.)),
        }
    }
}

fn rnn_weights<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    in_dim: i64,
    hidden_dim: i64,
    gate_dim: i64,
    num_directions: i64,
    c: RNNConfig,
) -> Vec<Tensor> {
    let vs = vs.borrow();
    let mut flat_weights = vec![];
    for layer_idx in 0..c.num_layers {
        for direction_idx in 0..num_directions {
            let in_dim = if layer_idx == 0 { in_dim } else { hidden_dim * num_directions };
            let suffix = if direction_idx == 1 { "_reverse" } else { "" };
            let w_ih = vs.var(
                &format!("weight_ih_l{layer_idx}{suffix}"),
                &[gate_dim, in_dim],
                c.w_ih_init,
            );
            let w_hh = vs.var(
                &format!("weight_hh_l{layer_idx}{suffix}"),
                &[gate_dim, hidden_dim],
                c.w_hh_init,
            );
            flat_weights.push(w_ih);
            flat_weights.push(w_hh);
            if c.has_biases {
                let b_ih = vs.var(
                    &format!("bias_ih_l{layer_idx}{suffix}"),
                    &[gate_dim],
                    c.b_ih_init.unwrap(),
                );
                let b_hh = vs.var(
                    &format!("bias_hh_l{layer_idx}{suffix}"),
                    &[gate_dim],
                    c.b_hh_init.unwrap(),
                );
                flat_weights.push(b_ih);
                flat_weights.push(b_hh);
            }
        }
    }
    flat_weights
}

/// A Long Short-Term Memory (LSTM) layer.
///
/// <https://en.wikipedia.org/wiki/Long_short-term_memory>
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug)]
pub struct LSTM {
    flat_weights: Vec<Tensor>,
    hidden_dim: i64,
    config: RNNConfig,
}

/// Creates a LSTM layer.
pub fn lstm<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    in_dim: i64,
    hidden_dim: i64,
    c: RNNConfig,
) -> LSTM {
    let vs = vs.borrow();
    let num_directions = if c.bidirectional { 2 } else { 1 };
    let gate_dim = 4 * hidden_dim;
    let flat_weights = rnn_weights(vs, in_dim, hidden_dim, gate_dim, num_directions, c);

    if vs.device().is_cuda() && crate::Cuda::cudnn_is_available() {
        let _ = Tensor::internal_cudnn_rnn_flatten_weight(
            &flat_weights,
            4,
            in_dim,
            2, /* 2 for LSTM see rnn.cpp in pytorch */
            hidden_dim,
            0, /* disables projections */
            c.num_layers,
            c.batch_first,
            c.bidirectional,
        );
    }
    LSTM { flat_weights, hidden_dim, config: c }
}

impl RNN for LSTM {
    type State = LSTMState;

    fn zero_state(&self, batch_dim: i64) -> LSTMState {
        let num_directions = if self.config.bidirectional { 2 } else { 1 };
        let layer_dim = self.config.num_layers * num_directions;
        let shape = [layer_dim, batch_dim, self.hidden_dim];
        let zeros =
            Tensor::zeros(shape, (self.flat_weights[0].kind(), self.flat_weights[0].device()));
        LSTMState((zeros.shallow_clone(), zeros.shallow_clone()))
    }

    fn step(&self, input: &Tensor, in_state: &LSTMState) -> LSTMState {
        let input = input.unsqueeze(1);
        let (_output, state) = self.seq_init(&input, in_state);
        state
    }

    fn seq_init(&self, input: &Tensor, in_state: &LSTMState) -> (Tensor, LSTMState) {
        let LSTMState((h, c)) = in_state;
        let flat_weights = self.flat_weights.iter().collect::<Vec<_>>();
        let (output, h, c) = input.lstm(
            &[h, c],
            &flat_weights,
            self.config.has_biases,
            self.config.num_layers,
            self.config.dropout,
            self.config.train,
            self.config.bidirectional,
            self.config.batch_first,
        );
        (output, LSTMState((h, c)))
    }
}

impl PackedRNN for LSTM {
    fn seq_packed_init(
        &self,
        input: &PackedSequence,
        state: &LSTMState,
    ) -> Result<(PackedSequence, LSTMState)> {
        let (data, sizes) = packed_input(input, &self.flat_weights)?;
        let LSTMState((h, c)) = state;
        let h = packed_state(input, h, self.hidden_dim, self.config)?;
        let c = packed_state(input, c, self.hidden_dim, self.config)?;
        let weights: Vec<_> = self.flat_weights.iter().collect();
        let (output, h, c) = Tensor::f_lstm_data(
            data,
            sizes,
            &[&h, &c],
            &weights,
            self.config.has_biases,
            self.config.num_layers,
            self.config.dropout,
            self.config.train,
            self.config.bidirectional,
        )?;
        Ok((
            input.with_data(output)?,
            LSTMState((input.restore_batch(&h, 1)?, input.restore_batch(&c, 1)?)),
        ))
    }
}

/// A GRU state, this contains a single tensor.
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug)]
pub struct GRUState(pub Tensor);

impl GRUState {
    pub fn value(&self) -> Tensor {
        self.0.shallow_clone()
    }
}

/// A Gated Recurrent Unit (GRU) layer.
///
/// <https://en.wikipedia.org/wiki/Gated_recurrent_unit>
#[allow(clippy::upper_case_acronyms)]
#[derive(Debug)]
pub struct GRU {
    flat_weights: Vec<Tensor>,
    hidden_dim: i64,
    config: RNNConfig,
}

/// Creates a new GRU layer.
pub fn gru<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    in_dim: i64,
    hidden_dim: i64,
    c: RNNConfig,
) -> GRU {
    let vs = vs.borrow();
    let num_directions = if c.bidirectional { 2 } else { 1 };
    let gate_dim = 3 * hidden_dim;
    let flat_weights = rnn_weights(vs, in_dim, hidden_dim, gate_dim, num_directions, c);

    if vs.device().is_cuda() && crate::Cuda::cudnn_is_available() {
        let _ = Tensor::internal_cudnn_rnn_flatten_weight(
            &flat_weights,
            4,
            in_dim,
            3, /* 3 for GRU see rnn.cpp in pytorch */
            hidden_dim,
            0, /* disables projections */
            c.num_layers,
            c.batch_first,
            c.bidirectional,
        );
    }
    GRU { flat_weights, hidden_dim, config: c }
}

impl RNN for GRU {
    type State = GRUState;

    fn zero_state(&self, batch_dim: i64) -> GRUState {
        let num_directions = if self.config.bidirectional { 2 } else { 1 };
        let layer_dim = self.config.num_layers * num_directions;
        let shape = [layer_dim, batch_dim, self.hidden_dim];
        GRUState(Tensor::zeros(shape, (self.flat_weights[0].kind(), self.flat_weights[0].device())))
    }

    fn step(&self, input: &Tensor, in_state: &GRUState) -> GRUState {
        let input = input.unsqueeze(1);
        let (_output, state) = self.seq_init(&input, in_state);
        state
    }

    fn seq_init(&self, input: &Tensor, in_state: &GRUState) -> (Tensor, GRUState) {
        let GRUState(h) = in_state;
        let (output, h) = input.gru(
            h,
            &self.flat_weights,
            self.config.has_biases,
            self.config.num_layers,
            self.config.dropout,
            self.config.train,
            self.config.bidirectional,
            self.config.batch_first,
        );
        (output, GRUState(h))
    }
}

impl PackedRNN for GRU {
    fn seq_packed_init(
        &self,
        input: &PackedSequence,
        state: &GRUState,
    ) -> Result<(PackedSequence, GRUState)> {
        let (data, sizes) = packed_input(input, &self.flat_weights)?;
        let state = packed_state(input, &state.0, self.hidden_dim, self.config)?;
        let (output, h) = Tensor::f_gru_data(
            data,
            sizes,
            &state,
            &self.flat_weights,
            self.config.has_biases,
            self.config.num_layers,
            self.config.dropout,
            self.config.train,
            self.config.bidirectional,
        )?;
        Ok((input.with_data(output)?, GRUState(input.restore_batch(&h, 1)?)))
    }
}

/// Activation used by an Elman recurrent network.
#[derive(Debug, Clone, Copy, Default)]
pub enum RNNActivation {
    #[default]
    Tanh,
    ReLU,
}

/// A sequence of Elman recurrent layers.
#[derive(Debug)]
pub struct ElmanRNN {
    flat_weights: Vec<Tensor>,
    hidden_dim: i64,
    config: RNNConfig,
    activation: RNNActivation,
}

pub fn rnn<'a>(
    vs: impl Borrow<crate::nn::Path<'a>>,
    in_dim: i64,
    hidden_dim: i64,
    config: RNNConfig,
    activation: RNNActivation,
) -> ElmanRNN {
    assert!(in_dim > 0 && hidden_dim > 0 && config.num_layers > 0, "invalid RNN dimensions");
    let num_directions = if config.bidirectional { 2 } else { 1 };
    let flat_weights = rnn_weights(vs, in_dim, hidden_dim, hidden_dim, num_directions, config);
    ElmanRNN { flat_weights, hidden_dim, config, activation }
}

impl ElmanRNN {
    pub fn try_seq_t(
        &self,
        input: &Tensor,
        state: Option<&Tensor>,
        train: bool,
    ) -> crate::Result<(Tensor, Tensor)> {
        let unbatched = input.dim() == 2;
        if !unbatched && input.dim() != 3 {
            return Err(crate::RthError::Shape(
                "an RNN sequence must have rank two or three".into(),
            ));
        }
        let batch_axis = i64::from(!self.config.batch_first);
        let input = if unbatched { input.f_unsqueeze(batch_axis)? } else { input.shallow_clone() };
        let state = match state {
            Some(state) if unbatched => state.f_unsqueeze(1)?,
            Some(state) => state.shallow_clone(),
            None => self.zero_state(input.size()[batch_axis as usize]),
        };
        let kernel = match self.activation {
            RNNActivation::Tanh => Tensor::f_rnn_tanh::<Tensor>,
            RNNActivation::ReLU => Tensor::f_rnn_relu::<Tensor>,
        };
        let (output, state) = kernel(
            &input,
            &state,
            &self.flat_weights,
            self.config.has_biases,
            self.config.num_layers,
            self.config.dropout,
            train,
            self.config.bidirectional,
            self.config.batch_first,
        )?;
        if unbatched {
            Ok((output.f_squeeze_dim(batch_axis)?, state.f_squeeze_dim(1)?))
        } else {
            Ok((output, state))
        }
    }
}

impl RNN for ElmanRNN {
    type State = Tensor;

    fn zero_state(&self, batch_dim: i64) -> Tensor {
        let directions = if self.config.bidirectional { 2 } else { 1 };
        let weight = &self.flat_weights[0];
        Tensor::zeros(
            [self.config.num_layers * directions, batch_dim, self.hidden_dim],
            (weight.kind(), weight.device()),
        )
    }

    fn step(&self, input: &Tensor, state: &Tensor) -> Tensor {
        let seq_axis = i64::from(self.config.batch_first);
        self.seq_init(&input.unsqueeze(seq_axis), state).1
    }

    fn seq(&self, input: &Tensor) -> (Tensor, Tensor) {
        self.try_seq_t(input, None, self.config.train).unwrap()
    }

    fn seq_init(&self, input: &Tensor, state: &Tensor) -> (Tensor, Tensor) {
        self.try_seq_t(input, Some(state), self.config.train).unwrap()
    }
}

impl PackedRNN for ElmanRNN {
    fn seq_packed_init(
        &self,
        input: &PackedSequence,
        state: &Tensor,
    ) -> Result<(PackedSequence, Tensor)> {
        let (data, sizes) = packed_input(input, &self.flat_weights)?;
        let state = packed_state(input, state, self.hidden_dim, self.config)?;
        let kernel = match self.activation {
            RNNActivation::Tanh => Tensor::f_rnn_tanh_data::<Tensor>,
            RNNActivation::ReLU => Tensor::f_rnn_relu_data::<Tensor>,
        };
        let (output, h) = kernel(
            data,
            sizes,
            &state,
            &self.flat_weights,
            self.config.has_biases,
            self.config.num_layers,
            self.config.dropout,
            self.config.train,
            self.config.bidirectional,
        )?;
        Ok((input.with_data(output)?, input.restore_batch(&h, 1)?))
    }
}

#[derive(Debug)]
pub struct RecurrentCellWeights {
    pub weight_ih: Tensor,
    pub weight_hh: Tensor,
    pub bias_ih: Option<Tensor>,
    pub bias_hh: Option<Tensor>,
}

fn cell_weights(
    vs: &crate::nn::Path<'_>,
    input: i64,
    hidden: i64,
    gates: i64,
    bias: bool,
) -> RecurrentCellWeights {
    assert!(input > 0 && hidden > 0, "invalid recurrent cell dimensions");
    let limit = (hidden as f64).sqrt().recip();
    let init = crate::nn::Init::Uniform { lo: -limit, up: limit };
    RecurrentCellWeights {
        weight_ih: vs.var("weight_ih", &[hidden * gates, input], init),
        weight_hh: vs.var("weight_hh", &[hidden * gates, hidden], init),
        bias_ih: bias.then(|| vs.var("bias_ih", &[hidden * gates], init)),
        bias_hh: bias.then(|| vs.var("bias_hh", &[hidden * gates], init)),
    }
}

impl RecurrentCellWeights {
    fn prepare_input(&self, input: &Tensor) -> crate::Result<(Tensor, bool)> {
        match input.dim() {
            1 => Ok((input.f_unsqueeze(0)?, true)),
            2 => Ok((input.shallow_clone(), false)),
            _ => Err(crate::RthError::Shape(
                "recurrent cell inputs must have rank one or two".into(),
            )),
        }
    }

    fn prepare_state(
        &self,
        input: &Tensor,
        state: Option<&Tensor>,
        unbatched: bool,
    ) -> crate::Result<Tensor> {
        match state {
            Some(state) if unbatched => state.f_unsqueeze(0),
            Some(state) => Ok(state.shallow_clone()),
            None => Tensor::f_zeros(
                [input.size()[0], self.weight_hh.size()[1]],
                (input.f_kind()?, input.device()),
            ),
        }
    }
}

#[derive(Debug)]
pub struct RNNCell {
    pub weights: RecurrentCellWeights,
    pub activation: RNNActivation,
}

pub fn rnn_cell<'a>(
    vs: impl Borrow<crate::nn::Path<'a>>,
    input: i64,
    hidden: i64,
    bias: bool,
    activation: RNNActivation,
) -> RNNCell {
    RNNCell { weights: cell_weights(vs.borrow(), input, hidden, 1, bias), activation }
}

#[derive(Debug)]
pub struct GRUCell {
    pub weights: RecurrentCellWeights,
}

pub fn gru_cell<'a>(
    vs: impl Borrow<crate::nn::Path<'a>>,
    input: i64,
    hidden: i64,
    bias: bool,
) -> GRUCell {
    GRUCell { weights: cell_weights(vs.borrow(), input, hidden, 3, bias) }
}

#[derive(Debug)]
pub struct LSTMCell {
    pub weights: RecurrentCellWeights,
}

pub fn lstm_cell<'a>(
    vs: impl Borrow<crate::nn::Path<'a>>,
    input: i64,
    hidden: i64,
    bias: bool,
) -> LSTMCell {
    LSTMCell { weights: cell_weights(vs.borrow(), input, hidden, 4, bias) }
}

impl RNNCell {
    pub fn try_forward(&self, input: &Tensor, state: Option<&Tensor>) -> crate::Result<Tensor> {
        let kernel = match self.activation {
            RNNActivation::ReLU => Tensor::f_rnn_relu_cell::<&Tensor>,
            RNNActivation::Tanh => Tensor::f_rnn_tanh_cell::<&Tensor>,
        };
        single_state_cell(&self.weights, input, state, kernel)
    }
}

impl GRUCell {
    pub fn try_forward(&self, input: &Tensor, state: Option<&Tensor>) -> crate::Result<Tensor> {
        single_state_cell(&self.weights, input, state, Tensor::f_gru_cell::<&Tensor>)
    }
}

fn single_state_cell<'a>(
    weights: &'a RecurrentCellWeights,
    input: &Tensor,
    state: Option<&Tensor>,
    kernel: impl FnOnce(
        &Tensor,
        &Tensor,
        &Tensor,
        &Tensor,
        Option<&'a Tensor>,
        Option<&'a Tensor>,
    ) -> crate::Result<Tensor>,
) -> crate::Result<Tensor> {
    let (input, unbatched) = weights.prepare_input(input)?;
    let state = weights.prepare_state(&input, state, unbatched)?;
    let output = kernel(
        &input,
        &state,
        &weights.weight_ih,
        &weights.weight_hh,
        weights.bias_ih.as_ref(),
        weights.bias_hh.as_ref(),
    )?;
    if unbatched {
        output.f_squeeze_dim(0)
    } else {
        Ok(output)
    }
}

impl LSTMCell {
    pub fn try_forward(
        &self,
        input: &Tensor,
        state: Option<&LSTMState>,
    ) -> crate::Result<LSTMState> {
        let weights = &self.weights;
        let (input, unbatched) = weights.prepare_input(input)?;
        let h = weights.prepare_state(&input, state.map(|state| &(state.0).0), unbatched)?;
        let c = weights.prepare_state(&input, state.map(|state| &(state.0).1), unbatched)?;
        let (h, c) = input.f_lstm_cell(
            &[&h, &c],
            &weights.weight_ih,
            &weights.weight_hh,
            weights.bias_ih.as_ref(),
            weights.bias_hh.as_ref(),
        )?;
        if unbatched {
            Ok(LSTMState((h.f_squeeze_dim(0)?, c.f_squeeze_dim(0)?)))
        } else {
            Ok(LSTMState((h, c)))
        }
    }
}
