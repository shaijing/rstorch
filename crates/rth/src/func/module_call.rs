use super::error;
use crate::{Result, Tensor};
use std::collections::HashMap;

/// Parameters and buffers keyed by their fully qualified VarStore names.
pub type NamedTensors = HashMap<String, Tensor>;

#[derive(Debug, Clone, Copy, Default)]
pub struct FunctionalCallOptions {
    /// Require exactly the same parameter and buffer names as the original state.
    pub strict: bool,
}

/// Calls a stateless forward function with replacement parameters and buffers.
/// Pass `VarStore::variables()` as the original state. The callback receives
/// shallow handles, so gradients flow to replacements, and in-place changes
/// affect the passed state. Implement forward in terms of the supplied map
/// rather than closing over the parameters of a stateful module.
///
/// ```
/// use rth::{nn, Tensor, Device};
/// use rth::func::{functional_call, FunctionalCallOptions, NamedTensors};
///
/// # fn main() -> rth::Result<()> {
/// let store = nn::VarStore::new(Device::Cpu);
/// let _layer = nn::linear(store.root(), 2, 1, Default::default());
/// let input = Tensor::from_slice(&[3.0f32, 4.0]);
/// let state = store.variables();
/// let overrides = NamedTensors::from([
///     ("weight".into(), Tensor::from_slice(&[1.0f32, 2.0]).reshape([1, 2])),
/// ]);
/// let output = functional_call(
///     |params| input.f_linear(&params["weight"], params.get("bias")),
///     &state,
///     &overrides,
///     FunctionalCallOptions::default(),
/// )?;
/// assert_eq!(output.size(), [1]);
/// # Ok(())
/// # }
/// ```
pub fn functional_call<T>(
    f: impl FnOnce(&NamedTensors) -> Result<T>,
    original: &NamedTensors,
    replacements: &NamedTensors,
    options: FunctionalCallOptions,
) -> Result<T> {
    if options.strict {
        let mut missing: Vec<_> =
            original.keys().filter(|key| !replacements.contains_key(*key)).collect();
        let mut unexpected: Vec<_> =
            replacements.keys().filter(|key| !original.contains_key(*key)).collect();
        if !missing.is_empty() || !unexpected.is_empty() {
            missing.sort_unstable();
            unexpected.sort_unstable();
            return Err(error(format!(
                "functional_call parameter names differ (missing {missing:?}, unexpected {unexpected:?})"
            )));
        }
    }
    let state = original
        .iter()
        .filter(|(name, _)| !replacements.contains_key(*name))
        .chain(replacements)
        .map(|(name, tensor)| (name.clone(), tensor.shallow_clone()))
        .collect();
    f(&state)
}
