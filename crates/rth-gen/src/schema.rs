//! Input AST for the Declarations.yaml dialect.
//! Arguments use C++ API order, which can differ from dispatcher schema order.

use serde::Deserialize;

#[derive(Clone, Deserialize)]
pub(crate) struct Declaration {
    pub name: String,
    pub operator_name: String,
    pub overload_name: String,
    pub deprecated: bool,
    pub method_of: Vec<MethodOf>,
    pub arguments: Vec<DeclarationArg>,
    pub returns: Vec<ReturnType>,
}

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
pub(crate) enum MethodOf {
    #[serde(rename = "namespace")]
    Namespace,
    Tensor,
    #[serde(other)]
    Other,
}

#[derive(Clone, Deserialize)]
pub(crate) struct DeclarationArg {
    pub name: String,
    pub dynamic_type: String,
    #[serde(default)]
    pub is_nullable: bool,
    #[serde(default, rename = "default", deserialize_with = "present")]
    pub has_default: bool,
}

fn present<'de, D: serde::Deserializer<'de>>(value: D) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(value).map(|_| true)
}

#[derive(Deserialize, Clone)]
pub(crate) struct ReturnType {
    pub dynamic_type: String,
}

pub(crate) fn parse(yaml: &str) -> Result<Vec<Declaration>, serde_yaml::Error> {
    serde_yaml::from_str(yaml)
}
