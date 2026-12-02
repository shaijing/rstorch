//! A sequential layer used to chain multiple layers and closures.
use super::{Module, ModuleT};
use crate::Tensor;

/// A sequential layer combining multiple other layers.
#[derive(Debug)]
pub struct Sequential {
    layers: Vec<Box<dyn Module>>,
}

/// Creates a new empty sequential layer.
pub fn seq() -> Sequential {
    Sequential { layers: vec![] }
}

impl Sequential {
    /// The number of sub-layers embedded in this layer.
    pub fn len(&self) -> i64 {
        self.layers.len() as i64
    }

    /// Returns true if this layer does not have any sub-layer.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl Module for Sequential {
    fn forward(&self, xs: &Tensor) -> Tensor {
        if self.layers.is_empty() {
            xs.shallow_clone()
        } else {
            let xs = self.layers[0].forward(xs);
            self.layers.iter().skip(1).fold(xs, |xs, layer| layer.forward(&xs))
        }
    }
}

impl Sequential {
    /// Appends a layer after all the current layers.
    #[allow(clippy::should_implement_trait)]
    pub fn add<M: Module + 'static>(mut self, layer: M) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    /// Appends a closure after all the current layers.
    pub fn add_fn<F>(self, f: F) -> Self
    where
        F: 'static + Fn(&Tensor) -> Tensor + Send,
    {
        self.add(super::func(f))
    }

    /// Applies the forward pass and returns the output for each layer.
    pub fn forward_all(&self, xs: &Tensor, n: Option<usize>) -> Vec<Tensor> {
        if self.layers.is_empty() {
            vec![xs.shallow_clone()]
        } else {
            let n = n.unwrap_or(self.layers.len());
            let xs = self.layers[0].forward(xs);
            let mut vec = vec![];
            let out = self.layers.iter().take(n).skip(1).fold(xs, |xs, layer| {
                let out = layer.forward(&xs);
                vec.push(xs);
                out
            });
            vec.push(out);
            vec
        }
    }
}

/// A sequential layer combining new layers with support for a training mode.
#[derive(Debug)]
pub struct SequentialT {
    layers: Vec<Box<dyn ModuleT>>,
}

/// Creates a new empty sequential layer.
pub fn seq_t() -> SequentialT {
    SequentialT { layers: vec![] }
}

impl SequentialT {
    /// The number of sub-layers embedded in this layer.
    pub fn len(&self) -> i64 {
        self.layers.len() as i64
    }

    /// Returns true if this layer does not have any sub-layer.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

impl ModuleT for SequentialT {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        if self.layers.is_empty() {
            xs.shallow_clone()
        } else {
            let xs = self.layers[0].forward_t(xs, train);
            self.layers.iter().skip(1).fold(xs, |xs, layer| layer.forward_t(&xs, train))
        }
    }
}

impl SequentialT {
    /// Appends a layer after all the current layers.
    #[allow(clippy::should_implement_trait)]
    pub fn add<M: ModuleT + 'static>(mut self, layer: M) -> Self {
        self.layers.push(Box::new(layer));
        self
    }

    /// Appends a closure after all the current layers.
    pub fn add_fn<F>(self, f: F) -> Self
    where
        F: 'static + Fn(&Tensor) -> Tensor + Send,
    {
        self.add(super::func(f))
    }

    /// Appends a closure after all the current layers.
    pub fn add_fn_t<F>(self, f: F) -> Self
    where
        F: 'static + Fn(&Tensor, bool) -> Tensor + Send,
    {
        self.add(super::func_t(f))
    }

    /// Applies the forward pass and returns the output for each layer.
    pub fn forward_all_t(&self, xs: &Tensor, train: bool, n: Option<usize>) -> Vec<Tensor> {
        if self.layers.is_empty() {
            vec![xs.shallow_clone()]
        } else {
            let n = n.unwrap_or(self.layers.len());
            let xs = self.layers[0].forward_t(xs, train);
            let mut vec = vec![];
            let out = self.layers.iter().take(n).skip(1).fold(xs, |xs, layer| {
                let out = layer.forward_t(&xs, train);
                vec.push(xs);
                out
            });
            vec.push(out);
            vec
        }
    }
}

/// An ordered collection of modules without an implicit forward pass.
#[derive(Debug, Default)]
pub struct ModuleList {
    layers: Vec<Box<dyn ModuleT>>,
}

impl ModuleList {
    pub fn push(&mut self, layer: impl ModuleT + 'static) {
        self.layers.push(Box::new(layer));
    }

    pub fn get(&self, index: usize) -> Option<&dyn ModuleT> {
        self.layers.get(index).map(Box::as_ref)
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &dyn ModuleT> {
        self.layers.iter().map(Box::as_ref)
    }
}

/// A named, insertion-ordered collection of modules.
#[derive(Debug, Default)]
pub struct ModuleDict {
    layers: Vec<(String, Box<dyn ModuleT>)>,
}

impl ModuleDict {
    pub fn insert(&mut self, name: impl Into<String>, layer: impl ModuleT + 'static) {
        let name = name.into();
        assert!(!name.is_empty() && !name.contains('.'), "invalid module name");
        if let Some((_, existing)) = self.layers.iter_mut().find(|(key, _)| *key == name) {
            *existing = Box::new(layer);
        } else {
            self.layers.push((name, Box::new(layer)));
        }
    }

    pub fn get(&self, name: &str) -> Option<&dyn ModuleT> {
        self.layers.iter().find(|(key, _)| key == name).map(|(_, layer)| layer.as_ref())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &dyn ModuleT)> {
        self.layers.iter().map(|(name, layer)| (name.as_str(), layer.as_ref()))
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }
}

/// An indexed set of trainable tensors registered in a VarStore path.
#[derive(Debug, Default)]
pub struct ParameterList {
    values: Vec<Tensor>,
}

impl ParameterList {
    pub fn new(
        vs: &crate::nn::Path<'_>,
        tensors: impl IntoIterator<Item = Tensor>,
    ) -> crate::Result<Self> {
        let pairs =
            tensors.into_iter().enumerate().map(|(index, tensor)| (index.to_string(), tensor));
        let values =
            register_parameters(vs, pairs)?.into_iter().map(|(_, tensor)| tensor).collect();
        Ok(Self { values })
    }

    pub fn get(&self, index: usize) -> Option<&Tensor> {
        self.values.get(index)
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = &Tensor> {
        self.values.iter()
    }
}

/// Named trainable tensors in insertion order, registered in a VarStore path.
#[derive(Debug, Default)]
pub struct ParameterDict {
    values: Vec<(String, Tensor)>,
}

impl ParameterDict {
    pub fn new(
        vs: &crate::nn::Path<'_>,
        tensors: impl IntoIterator<Item = (String, Tensor)>,
    ) -> crate::Result<Self> {
        Ok(Self { values: register_parameters(vs, tensors)? })
    }

    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.values.iter().find(|(key, _)| key == name).map(|(_, value)| value)
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.values.iter().map(|(key, value)| (key.as_str(), value))
    }
}

fn register_parameters(
    vs: &crate::nn::Path<'_>,
    tensors: impl IntoIterator<Item = (String, Tensor)>,
) -> crate::Result<Vec<(String, Tensor)>> {
    let mut names = std::collections::HashSet::new();
    let mut parameters = Vec::new();
    for (name, tensor) in tensors {
        if name.is_empty()
            || name.contains('.')
            || !names.insert(name.clone())
            || vs.get(&name).is_some()
        {
            return Err(crate::RthError::Shape(format!(
                "invalid or duplicate parameter name {name:?}"
            )));
        }
        if !tensor.defined() || !(tensor.f_is_floating_point()? || tensor.f_is_complex()?) {
            return Err(crate::RthError::Kind(
                "trainable parameters must be floating-point or complex".into(),
            ));
        }
        parameters.push((name, tensor.f_detach()?.f_to_device(vs.device())?));
    }
    Ok(parameters
        .into_iter()
        .map(|(name, tensor)| {
            let tensor = vs.add(&name, tensor, true);
            (name, tensor)
        })
        .collect())
}
