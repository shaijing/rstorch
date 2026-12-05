//! Random-number generation.

use crate::cuda::cuda_index;
use crate::{Device, Result, Tensor};
use rth_sys::{GeneratorHandle, at_generator_get_state, at_generator_set_state};

/// A LibTorch random-number generator that can be supplied to sampling operators.
pub struct Generator {
    pub(crate) handle: GeneratorHandle,
}

impl Generator {
    /// Creates an independent generator seeded with `seed`.
    pub fn new(device: Device, seed: u64) -> Result<Self> {
        Self::create(device, seed, false)
    }

    /// Returns a handle to the shared default generator for `device`.
    pub fn default_for(device: Device) -> Result<Self> {
        Self::create(device, 0, true)
    }

    fn create(device: Device, seed: u64, default: bool) -> Result<Self> {
        let device = match device {
            Device::Cuda(index) => cuda_index(index)?,
            device => device.c_int(),
        };
        let handle = GeneratorHandle::new(device, seed, default).map_err(crate::RthError::Torch)?;
        Ok(Self { handle })
    }

    pub fn manual_seed(&mut self, seed: u64) -> Result<()> {
        self.handle.manual_seed(seed).map_err(crate::RthError::Torch)
    }

    pub fn state(&self) -> Result<Tensor> {
        let c_tensor = unsafe_torch_err!(at_generator_get_state(self.handle.as_ptr()));
        Ok(Tensor { c_tensor })
    }

    pub fn set_state(&mut self, state: &Tensor) -> Result<()> {
        unsafe_torch_err!(at_generator_set_state(self.handle.as_ptr(), state.c_tensor));
        Ok(())
    }
}

/// Sets the random seed used by torch.
pub fn manual_seed(seed: i64) {
    rth_sys::random::manual_seed(seed).unwrap()
}

/// Runs a callback and restores RNG state for the listed default generators,
/// including on unwind. Scopes may nest. They share the default generators
/// with other threads, so callers must coordinate concurrent random draws.
pub fn fork_rng<T>(devices: &[Device], f: impl FnOnce() -> Result<T>) -> Result<T> {
    let mut states = Vec::new();
    for &device in devices {
        let generator = Generator::default_for(device)?;
        let state = generator.state()?;
        states.push((generator, state));
    }
    let mut guard = RngRestore(states);
    let result = f();
    let restore = guard.restore();
    result.and_then(|value| restore.map(|()| value))
}

struct RngRestore(Vec<(Generator, Tensor)>);

impl RngRestore {
    fn restore(&mut self) -> Result<()> {
        let mut result = Ok(());
        while let Some((mut generator, state)) = self.0.pop() {
            if let Err(error) = generator.set_state(&state) {
                result = Err(error);
            }
        }
        result
    }
}

impl Drop for RngRestore {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

/// Joe-Kuo Sobol low-discrepancy sequence backed by ATen's CPU kernels.
#[derive(Debug)]
pub struct SobolEngine {
    state: Tensor,
    shift: Tensor,
    quasi: Tensor,
    dimension: i64,
    generated: i64,
}

/// Scrambling policy for a Sobol sequence.
#[derive(Default)]
pub enum SobolScramble<'a> {
    #[default]
    Disabled,
    Random,
    Generator(&'a Generator),
}

impl SobolEngine {
    const BITS: i64 = 30;

    pub fn new(dimension: i64, scramble: SobolScramble<'_>) -> Result<Self> {
        if !(1..=21201).contains(&dimension) {
            return Err(sobol_error("Sobol dimension must be in 1..=21201"));
        }
        let options = (crate::Kind::Int64, Device::Cpu);
        let mut state = Tensor::f_zeros([dimension, Self::BITS], options)?;
        let _ = state.f_internal_sobol_engine_initialize_state_(dimension)?;
        let generator = match scramble {
            SobolScramble::Disabled => None,
            SobolScramble::Random => Some(None),
            SobolScramble::Generator(generator) => Some(Some(generator)),
        };
        let shift = if let Some(generator) = generator {
            let shifts =
                Tensor::f_randint_generator(2, [dimension, Self::BITS], generator, options)?;
            let powers =
                Tensor::f_from_slice(&(0..Self::BITS).map(|bit| 1i64 << bit).collect::<Vec<_>>())?;
            let ltm = Tensor::f_randint_generator(
                2,
                [dimension, Self::BITS, Self::BITS],
                generator,
                options,
            )?
            .f_tril(0)?;
            let _ = state.f_internal_sobol_engine_scramble_(&ltm, dimension)?;
            shifts.f_mv(&powers)?
        } else {
            Tensor::f_zeros([dimension], options)?
        };
        let quasi = shift.f_clone_with_memory_format(None)?;
        Ok(Self { state, shift, quasi, dimension, generated: 0 })
    }

    pub fn num_generated(&self) -> i64 {
        self.generated
    }

    pub fn reset(&mut self) -> Result<()> {
        self.quasi.f_copy_(&self.shift)?;
        self.generated = 0;
        Ok(())
    }

    pub fn draw(&mut self, count: i64, kind: crate::Kind) -> Result<Tensor> {
        let end = self.end(count)?;
        if !matches!(kind, crate::Kind::Float | crate::Kind::Double) {
            return Err(sobol_error("Sobol draws require Float or Double"));
        }
        if count == 0 {
            return Tensor::f_zeros([0, self.dimension], (kind, Device::Cpu));
        }
        let first = if self.generated == 0 {
            Some(
                self.shift
                    .f_to_kind(crate::Kind::Float)?
                    .f_div_scalar((1i64 << Self::BITS) as f64)?
                    .f_to_kind(kind)?
                    .f_unsqueeze(0)?,
            )
        } else {
            None
        };
        let count = count - i64::from(first.is_some());
        let result = if count == 0 {
            first.unwrap()
        } else {
            let (drawn, next) = Tensor::f_internal_sobol_engine_draw(
                &self.quasi,
                count,
                &self.state,
                self.dimension,
                self.generated.saturating_sub(1).max(0),
                kind,
            )?;
            let result =
                if let Some(first) = first { Tensor::f_cat(&[first, drawn], 0)? } else { drawn };
            self.quasi = next;
            result
        };
        self.generated = end;
        Ok(result)
    }

    pub fn draw_base2(&mut self, exponent: u32, kind: crate::Kind) -> Result<Tensor> {
        if exponent > Self::BITS as u32 {
            return Err(sobol_error("Sobol exponent exceeds the sequence length"));
        }
        let count = 1i64 << exponent;
        let end = self.end(count)?;
        if (end & (end - 1)) != 0 {
            return Err(sobol_error("Sobol total after draw_base2 must be a power of two"));
        }
        self.draw(count, kind)
    }

    pub fn fast_forward(&mut self, count: i64) -> Result<()> {
        let end = self.end(count)?;
        let steps = count - i64::from(self.generated == 0 && count > 0);
        if steps > 0 {
            let _ = self.quasi.f_internal_sobol_engine_ff_(
                steps,
                &self.state,
                self.dimension,
                self.generated.saturating_sub(1).max(0),
            )?;
        }
        self.generated = end;
        Ok(())
    }

    fn end(&self, count: i64) -> Result<i64> {
        self.generated
            .checked_add(count)
            .filter(|&end| count >= 0 && end <= (1i64 << Self::BITS))
            .ok_or_else(|| sobol_error("invalid Sobol count or sequence exhausted"))
    }
}

fn sobol_error(message: &str) -> crate::RthError {
    crate::RthError::Torch(message.into())
}
