//! Intermediate tensor extraction by explicitly named model stages.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;

use rth::{nn, CModule, Device, IValue, Result, RthError, Tensor};

/// A model that publishes stable feature names alongside its normal forward.
pub trait FeatureSource: nn::ModuleT {
    fn feature_nodes(&self) -> Vec<String>;

    fn forward_with_features_t(
        &self,
        input: &Tensor,
        train: bool,
        visit: &mut dyn FnMut(&str, &Tensor),
    ) -> Tensor;
}

#[derive(Debug)]
pub struct FeatureExtractor<M> {
    pub model: M,
    return_nodes: Vec<(String, String)>,
}

/// Selects model nodes and names their returned tensors.
///
/// Models need to expose their own stages through [FeatureSource]. For
/// arbitrary torchvision FX nodes, load a TorchScript feature extractor
/// produced by `export_torchvision.py features`.
pub fn create_feature_extractor<M: FeatureSource>(
    model: M,
    return_nodes: impl IntoIterator<Item = (impl Into<String>, impl Into<String>)>,
) -> Result<FeatureExtractor<M>> {
    let available: BTreeSet<_> = model.feature_nodes().into_iter().collect();
    let mut aliases = BTreeSet::new();
    let mut selected = Vec::new();
    for (node, alias) in return_nodes {
        let (node, alias) = (node.into(), alias.into());
        if !available.contains(&node) {
            return Err(invalid(format!("unknown feature node {node:?}")));
        }
        if alias.is_empty() || !aliases.insert(alias.clone()) {
            return Err(invalid(format!("empty or repeated feature output name {alias:?}")));
        }
        selected.push((node, alias));
    }
    if selected.is_empty() {
        return Err(invalid("select at least one feature node"));
    }
    Ok(FeatureExtractor { model, return_nodes: selected })
}

impl<M: FeatureSource> FeatureExtractor<M> {
    /// Returns tensors in request order, retaining their autograd history.
    pub fn forward_t(&self, input: &Tensor, train: bool) -> Result<Vec<(String, Tensor)>> {
        let mut captured = BTreeMap::new();
        let wanted: BTreeSet<_> = self.return_nodes.iter().map(|(node, _)| node.as_str()).collect();
        let mut duplicate = None;
        let _ = self.model.forward_with_features_t(input, train, &mut |name, value| {
            if wanted.contains(name) {
                if captured.insert(name.to_owned(), value.shallow_clone()).is_some() {
                    duplicate = Some(name.to_owned());
                }
            }
        });
        if let Some(name) = duplicate {
            return Err(invalid(format!("feature node {name:?} was emitted more than once")));
        }
        self.return_nodes
            .iter()
            .map(|(node, alias)| {
                captured.get(node).map(|tensor| (alias.clone(), tensor.shallow_clone())).ok_or_else(
                    || invalid(format!("feature node {node:?} was not reached in this forward")),
                )
            })
            .collect()
    }
}

/// A sequential model with application-defined names for each stage.
#[derive(Debug, Default)]
pub struct NamedSequential {
    stages: Vec<(String, Box<dyn nn::ModuleT>)>,
}

impl NamedSequential {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_stage(
        mut self,
        name: impl Into<String>,
        module: impl nn::ModuleT + 'static,
    ) -> Result<Self> {
        let name = name.into();
        if name.is_empty() || self.stages.iter().any(|(existing, _)| *existing == name) {
            return Err(invalid(format!("empty or repeated stage name {name:?}")));
        }
        self.stages.push((name, Box::new(module)));
        Ok(self)
    }
}

impl nn::ModuleT for NamedSequential {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.forward_with_features_t(input, train, &mut |_, _| {})
    }
}

impl FeatureSource for NamedSequential {
    fn feature_nodes(&self) -> Vec<String> {
        self.stages.iter().map(|(name, _)| name.clone()).collect()
    }

    fn forward_with_features_t(
        &self,
        input: &Tensor,
        train: bool,
        visit: &mut dyn FnMut(&str, &Tensor),
    ) -> Tensor {
        let mut output = input.shallow_clone();
        for (name, layer) in &self.stages {
            output = layer.forward_t(&output, train);
            visit(name, &output);
        }
        output
    }
}

/// Adds numbered stage names to an existing rstorch sequential model.
#[derive(Debug)]
pub struct SequentialFeatures(pub nn::SequentialT);

impl nn::ModuleT for SequentialFeatures {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.0.forward_t(input, train)
    }
}

impl FeatureSource for SequentialFeatures {
    fn feature_nodes(&self) -> Vec<String> {
        (0..self.0.len()).map(|index| index.to_string()).collect()
    }

    fn forward_with_features_t(
        &self,
        input: &Tensor,
        train: bool,
        visit: &mut dyn FnMut(&str, &Tensor),
    ) -> Tensor {
        if self.0.is_empty() {
            return input.shallow_clone();
        }
        let outputs = self.0.forward_all_t(input, train, None);
        for (index, output) in outputs.iter().enumerate() {
            visit(&index.to_string(), output);
        }
        outputs.last().unwrap().shallow_clone()
    }
}

/// Loads a TorchScript module whose output is a string-to-tensor dictionary.
/// It can be generated from torchvision's FX feature extractor.
pub struct ScriptedFeatureExtractor {
    module: CModule,
}

impl ScriptedFeatureExtractor {
    pub fn load(path: impl AsRef<Path>, device: Device) -> Result<Self> {
        let mut module = CModule::load_on_device(path, device)?;
        module.f_set_eval()?;
        Ok(Self { module })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Vec<(String, Tensor)>> {
        let output = self.module.forward_is(&[IValue::Tensor(input.shallow_clone())])?;
        let IValue::GenericDict(values) = output else {
            return Err(invalid("expected the feature module to return a tensor dictionary"));
        };
        values
            .into_iter()
            .map(|(key, value)| match (key, value) {
                (IValue::String(key), IValue::Tensor(value)) => Ok((key, value)),
                _ => Err(invalid("expected string feature names and tensor values")),
            })
            .collect()
    }
}

fn invalid(message: impl Into<String>) -> RthError {
    io::Error::new(io::ErrorKind::InvalidInput, message.into()).into()
}
