//! Input AST for the Declarations.yaml dialect.
//! Arguments use C++ API order, which can differ from dispatcher schema order.

use super::{schema_ast::SchemaType, schema_types};
use crate::codegen::schema_ast::{Alias, FunctionSchema};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Clone, Deserialize)]
pub(crate) struct Declaration {
    pub name: String,
    pub operator_name: String,
    pub overload_name: String,
    pub deprecated: bool,
    pub method_of: Vec<MethodOf>,
    pub arguments: Vec<DeclarationArg>,
    pub returns: Vec<ReturnType>,
    pub(super) schema_string: Option<String>,
    /// `None` means the declaration has no dispatcher schema (legacy input).
    #[serde(skip)]
    pub dispatcher_arity: Option<usize>,
    schema_order_arguments: Option<Vec<SchemaArgument>>,
}

#[derive(Clone, Deserialize)]
struct SchemaArgument {
    dynamic_type: Option<String>,
    #[serde(rename = "type")]
    cpp_type: Option<String>,
    size: Option<usize>,
    is_nullable: Option<bool>,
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
    #[serde(skip)]
    pub source: ParameterSource,
    #[serde(skip)]
    pub access: Access,
    pub name: String,
    pub dynamic_type: String,
    #[serde(rename = "type")]
    pub cpp_type: Option<String>,
    size: Option<usize>,
    #[serde(rename = "is_nullable")]
    nullable: Option<bool>,
    #[serde(skip)]
    pub is_nullable: bool,
    #[serde(default, rename = "default", deserialize_with = "default_value")]
    pub default: Option<serde_yaml::Value>,
}

/// Index in dispatcher schema order, scoped to one operator overload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ArgId(pub(crate) usize);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ParameterSource {
    #[default]
    Legacy,
    Dispatcher(ArgId),
    TensorOptions {
        dtype: ArgId,
        layout: ArgId,
        device: ArgId,
        pin_memory: ArgId,
    },
}

/// The dispatcher's write effect for this argument. It says nothing about
/// whether other tensor handles share its underlying storage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Access {
    #[default]
    Unknown,
    Read,
    Write,
}

fn default_value<'de, D: serde::Deserializer<'de>>(
    value: D,
) -> Result<Option<serde_yaml::Value>, D::Error> {
    serde_yaml::Value::deserialize(value).map(Some)
}

fn present<'de, D: serde::Deserializer<'de>>(value: D) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(value).map(|_| true)
}

/// Relationships declared by the dispatcher for a single return value.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum ReturnAlias {
    #[default]
    Unknown,
    Unannotated,
    MayAlias(Vec<ArgId>),
}

impl ReturnAlias {
    fn resolve(result: Option<&Alias<'_>>, schema: &FunctionSchema<'_>) -> Self {
        let Some(result) = result else { return Self::Unannotated };
        let labels = result.post_call_labels();
        if labels.contains(&"*") {
            return Self::Unknown;
        }

        let mut matched_labels = vec![false; labels.len()];
        let mut inputs = Vec::new();
        for (index, arg) in schema.arguments.iter().enumerate() {
            let Some(alias) = &arg.value.alias else { continue };
            let arg_labels = alias.post_call_labels();
            let mut matches = false;
            for (label, matched) in labels.iter().zip(&mut matched_labels) {
                if arg_labels.contains(label) || arg_labels.contains(&"*") {
                    *matched = true;
                    matches = true;
                }
            }
            if matches {
                inputs.push(ArgId(index));
            }
        }
        if matched_labels.into_iter().all(|matched| matched) {
            Self::MayAlias(inputs)
        } else {
            Self::Unknown
        }
    }
}

impl ParameterSource {
    pub(crate) fn contains(self, id: ArgId) -> bool {
        self.ids().any(|source| source == id)
    }

    pub(crate) fn ids(self) -> impl Iterator<Item = ArgId> {
        match self {
            Self::Legacy => [None; 4],
            Self::Dispatcher(arg) => [Some(arg), None, None, None],
            Self::TensorOptions { dtype, layout, device, pin_memory } => {
                [Some(dtype), Some(layout), Some(device), Some(pin_memory)]
            }
        }
        .into_iter()
        .flatten()
    }
}

#[derive(Deserialize, Clone)]
pub(crate) struct ReturnType {
    #[serde(rename = "type")]
    pub cpp_type: Option<String>,
    #[serde(skip)]
    pub alias: ReturnAlias,
    pub dynamic_type: String,
}

pub(crate) fn parse(yaml: &str) -> Result<Vec<Declaration>, Box<dyn std::error::Error>> {
    let mut declarations: Vec<Declaration> = serde_yaml::from_str(yaml)?;
    for declaration in &mut declarations {
        declaration.bind_schema()?;
    }
    Ok(declarations)
}

impl Declaration {
    fn bind_schema(&mut self) -> Result<(), String> {
        for arg in &mut self.arguments {
            arg.is_nullable = arg.nullable.unwrap_or(false);
        }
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
                let metadata_error = |detail: &str| {
                    format!("{}: argument {}: {detail} (schema: {text})", self.name, expected.name)
                };
                // torchgen marks out arguments with output instead of kwarg_only.
                if arg.keyword_only != (expected.kwarg_only || expected.output) {
                    return Err(metadata_error(
                        "keyword-only flag disagrees with schema_order_arguments",
                    ));
                }
                schema_types::check(
                    &arg.value.ty,
                    expected.dynamic_type.as_deref(),
                    expected.cpp_type.as_deref(),
                    expected.is_nullable,
                    expected.size,
                    false,
                )
                .map_err(|e| metadata_error(&e))?;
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
        for (i, (declaration, value)) in self.returns.iter_mut().zip(&schema.returns).enumerate() {
            schema_types::check(
                &value.ty,
                Some(&declaration.dynamic_type),
                declaration.cpp_type.as_deref(),
                None,
                None,
                true,
            )
            .map_err(|e| format!("{}: return {i}: {e} (schema: {text})", self.name))?;
            declaration.alias = ReturnAlias::resolve(value.alias.as_ref(), &schema);
        }
        let mut inputs: BTreeMap<_, _> = schema
            .arguments
            .iter()
            .enumerate()
            .map(|(index, arg)| {
                let name = arg.value.name.ok_or_else(|| error("unnamed schema argument"))?;
                Ok((name, ArgId(index)))
            })
            .collect::<Result<_, String>>()?;
        for arg in &mut self.arguments {
            let mut take = |name| {
                inputs.remove(name).ok_or_else(|| {
                format!("{}: C++ argument {} has no unbound dispatcher parameter {name} (schema: {text})",
                    self.name, arg.name)
            })
            };
            arg.source = if arg.dynamic_type == "at::TensorOptions" {
                ParameterSource::TensorOptions {
                    dtype: take("dtype")?,
                    layout: take("layout")?,
                    device: take("device")?,
                    pin_memory: take("pin_memory")?,
                }
            } else {
                ParameterSource::Dispatcher(take(arg.name.as_str())?)
            };
            let options = SchemaType::Base("TensorOptions");
            let ty = match arg.source {
                ParameterSource::Dispatcher(ArgId(i)) => &schema.arguments[i].value.ty,
                ParameterSource::TensorOptions { dtype, layout, device, pin_memory } => {
                    for (id, base) in [
                        (dtype, "ScalarType"),
                        (layout, "Layout"),
                        (device, "Device"),
                        (pin_memory, "bool"),
                    ] {
                        let field = &schema.arguments[id.0].value;
                        if !matches!(&field.ty, SchemaType::Optional(inner) if **inner == SchemaType::Base(base))
                        {
                            return Err(format!(
                                "{}: TensorOptions field {} expects {base}?, got {:?} (schema: {text})",
                                self.name,
                                field.name.unwrap_or_default(),
                                field.ty
                            ));
                        }
                    }
                    &options
                }
                ParameterSource::Legacy => unreachable!(),
            };
            arg.is_nullable = schema_types::check(
                ty,
                Some(&arg.dynamic_type),
                arg.cpp_type.as_deref(),
                arg.nullable,
                arg.size,
                false,
            )
            .map_err(|e| format!("{}: argument {}: {e} (schema: {text})", self.name, arg.name))?;

            arg.access = match arg.source {
                ParameterSource::Dispatcher(ArgId(index))
                    if schema.arguments[index]
                        .value
                        .alias
                        .as_ref()
                        .is_some_and(|alias| alias.writes) =>
                {
                    Access::Write
                }
                ParameterSource::Dispatcher(_) | ParameterSource::TensorOptions { .. } => {
                    Access::Read
                }
                ParameterSource::Legacy => Access::Unknown,
            };
        }
        if let Some(name) = inputs.keys().next() {
            return Err(format!(
                "{}: dispatcher parameter {name} has no C++ argument (schema: {text})",
                self.name
            ));
        }
        self.dispatcher_arity = Some(schema.arguments.len());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ArgId, FunctionSchema, ParameterSource, ReturnAlias, parse};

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
        let args = &declarations[0].arguments;
        assert_eq!(args[0].name, "out");
        assert_eq!(args[0].source, ParameterSource::Dispatcher(ArgId(1)));
        assert_eq!(args[1].source, ParameterSource::Dispatcher(ArgId(0)));

        let unmapped = fixture.replace("{name: out, dynamic_type", "{name: other, dynamic_type");
        let error = parse(&unmapped).err().unwrap().to_string();
        assert!(error.contains("abs_out: C++ argument other has no unbound dispatcher parameter"));

        let inconsistent = fixture.replace("annotation: \"a!\"", "annotation: \"a\"");
        let error = parse(&inconsistent).err().unwrap().to_string();
        assert!(error.contains("abs_out: argument out: alias annotation disagrees"));
    }

    #[test]
    fn associates_tensor_options_with_each_dispatcher_field() {
        let fixture = r#"
- name: zeros
  operator_name: zeros
  overload_name: ""
  deprecated: false
  method_of: [namespace]
  schema_string: aten::zeros(SymInt[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  arguments:
  - {name: size, dynamic_type: "at::IntArrayRef"}
  - {name: options, dynamic_type: "at::TensorOptions"}
  returns:
  - {dynamic_type: "at::Tensor"}
"#;
        let declarations = parse(fixture).unwrap();
        let args = &declarations[0].arguments;
        assert!(
            parse(&fixture.replace("Device? device", "bool? device"))
                .err()
                .unwrap()
                .to_string()
                .contains("field device")
        );
        assert_eq!(args[0].source, ParameterSource::Dispatcher(ArgId(0)));
        assert_eq!(
            args[1].source,
            ParameterSource::TensorOptions {
                dtype: ArgId(1),
                layout: ArgId(2),
                device: ArgId(3),
                pin_memory: ArgId(4),
            }
        );
    }

    #[test]
    fn resolves_return_aliases_in_dispatcher_order() {
        use ReturnAlias::{MayAlias, Unannotated, Unknown};

        for (text, expected) in [
            ("aten::add.Tensor(Tensor self, Tensor other) -> Tensor", vec![Unannotated]),
            ("aten::view(Tensor(a) self) -> Tensor(a)", vec![MayAlias(vec![ArgId(0)])]),
            (
                "aten::add_.Tensor(Tensor(a!) self, Tensor other) -> Tensor(a!)",
                vec![MayAlias(vec![ArgId(0)])],
            ),
            (
                "aten::add.out(Tensor self, Tensor other, *, Tensor(a!) out) -> Tensor(a!)",
                vec![MayAlias(vec![ArgId(2)])],
            ),
            ("aten::split(Tensor(a -> *) self) -> Tensor(a)[]", vec![MayAlias(vec![ArgId(0)])]),
            (
                "aten::example(Tensor(a -> b) self, Tensor(c) other) -> (Tensor(b|c), Tensor(b)[], int, Tensor(a), Tensor(b -> *))",
                vec![
                    MayAlias(vec![ArgId(0), ArgId(1)]),
                    MayAlias(vec![ArgId(0)]),
                    Unannotated,
                    Unknown,
                    Unknown,
                ],
            ),
        ] {
            let schema = FunctionSchema::parse(text).unwrap();
            let aliases: Vec<_> = schema
                .returns
                .iter()
                .map(|value| ReturnAlias::resolve(value.alias.as_ref(), &schema))
                .collect();
            assert_eq!(aliases, expected, "{text}");
        }
    }
}
