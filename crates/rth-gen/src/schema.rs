//! Input AST for the Declarations.yaml dialect.
//! Arguments use C++ API order, which can differ from dispatcher schema order.

use crate::schema_ast::{Alias, FunctionSchema};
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
    schema_string: Option<String>,
    schema_order_arguments: Option<Vec<SchemaArgument>>,
}

#[derive(Clone, Deserialize)]
struct SchemaArgument {
    name: String,
    annotation: Option<String>,
    #[serde(default)]
    kwarg_only: bool,
    #[serde(default)]
    output: bool,
    #[serde(default, rename = "default", deserialize_with = "present")]
    has_default: bool,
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

pub(crate) fn parse(yaml: &str) -> Result<Vec<Declaration>, Box<dyn std::error::Error>> {
    let declarations: Vec<Declaration> = serde_yaml::from_str(yaml)?;
    for declaration in &declarations {
        declaration.validate_schema()?;
    }
    Ok(declarations)
}

impl Declaration {
    fn validate_schema(&self) -> Result<(), String> {
        let Some(text) = &self.schema_string else { return Ok(()) };
        let error = |message| format!("{}: {message} (schema: {text})", self.name);
        let schema = FunctionSchema::parse(text).map_err(error)?;
        if schema.name.strip_prefix("aten::") != Some(self.operator_name.as_str())
            || schema.overload != self.overload_name
        {
            return Err(error("schema identity disagrees with declaration"));
        }
        if let Some(arguments) = &self.schema_order_arguments {
            if !schema
                .arguments
                .iter()
                .map(|arg| arg.value.name)
                .eq(arguments.iter().map(|arg| Some(arg.name.as_str())))
            {
                return Err(error("schema argument order disagrees with schema_order_arguments"));
            }
            for (arg, expected) in schema.arguments.iter().zip(arguments) {
                let metadata_error = |detail| {
                    format!("{}: argument {}: {detail} (schema: {text})", self.name, expected.name)
                };
                // torchgen marks out arguments with output instead of kwarg_only.
                if arg.keyword_only != (expected.kwarg_only || expected.output) {
                    return Err(metadata_error(
                        "keyword-only flag disagrees with schema_order_arguments",
                    ));
                }
                if arg.default.is_some() != expected.has_default {
                    return Err(metadata_error(
                        "default presence disagrees with schema_order_arguments",
                    ));
                }
                let alias = expected
                    .annotation
                    .as_deref()
                    .map(Alias::parse)
                    .transpose()
                    .map_err(metadata_error)?;
                if arg.value.alias != alias {
                    return Err(metadata_error(
                        "alias annotation disagrees with schema_order_arguments",
                    ));
                }
                if expected.output && !arg.value.alias.as_ref().is_some_and(|alias| alias.writes) {
                    return Err(metadata_error("output argument requires a writable alias"));
                }
            }
        }
        if schema.returns.len() != self.returns.len() {
            return Err(error("schema return arity disagrees with declaration"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::parse;

    #[test]
    fn validates_dispatcher_metadata_without_reordering_cpp_arguments() {
        let fixture = r#"
- name: abs_out
  operator_name: abs
  overload_name: out
  deprecated: false
  method_of: [namespace]
  schema_string: aten::abs.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  arguments:
  - {name: out, dynamic_type: "at::Tensor"}
  - {name: self, dynamic_type: "at::Tensor"}
  schema_order_arguments:
  - {name: self}
  - {name: out, output: true, annotation: "a!"}
  returns:
  - {dynamic_type: "at::Tensor"}
"#;
        let declarations = parse(fixture).unwrap();
        assert_eq!(declarations[0].arguments[0].name, "out");

        let inconsistent = fixture.replace("annotation: \"a!\"", "annotation: \"a\"");
        let error = parse(&inconsistent).err().unwrap().to_string();
        assert!(error.contains("abs_out: argument out: alias annotation disagrees"));
    }
}
