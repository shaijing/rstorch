//! Select supported operators, plan public variants and resolve overload names.

use crate::model::{
    Arg, ArgumentPassing, ArgumentPlan, BindingType, CallTarget, Function, ReturnItem, ReturnPlan,
    ReturnTransport, ScalarReturn,
};
use crate::schema::{self, Access, Declaration, MethodOf};
use std::collections::{btree_map::Entry, BTreeMap};

const EXCLUDED_FUNCTIONS: &[&str] = &[
    "multi_margin_loss_out",
    "log_softmax_backward_data",
    "softmax_backward_data",
    "clone",
    "copy",
    "copy_",
    "conv_transpose2d_backward_out",
    "conv_transpose3d_backward_out",
    "slow_conv_transpose2d_backward_out",
    "slow_conv_transpose3d_backward_out",
    "slow_conv3d_backward_out",
    "backward",
    "_amp_non_finite_check_and_unscale_",
    "size",
    "stride",
    "bernoulli_out",
    "nested_tensor",
    "arange_out",
    "dim",
    "numel",
    "is_contiguous",
];

const NO_TENSOR_OPTIONS: &[&str] = &[
    "zeros_like",
    "empty_like",
    "full_like",
    "ones_like",
    "rand_like",
    "randint_like",
    "randn_like",
];

const PREFIXED_FUNCTIONS: &[&str] =
    &["add", "add_", "div", "div_", "mul", "mul_", "sub", "sub_", "nll_loss", "to_mkldnn"];

const WITH_OPTIONAL_SCALAR_ARGS: &[&str] = &["arange", "baddbmm", "multi_margin_loss"];

const EXCLUDED_PREFIXES: &[&str] = &["_thnn_", "_th_", "thnn_", "th_", "sym_", "fbgemm_"];

const EXCLUDED_SUFFIXES: &[&str] = &["_forward", "_forward_out"];

struct Operator {
    name: String,
    overload: String,
    function: Function,
}

fn variants(declaration: Declaration) -> impl Iterator<Item = Operator> {
    let option = if [
        "celu",
        "elu",
        "hardtanh",
        "leaky_relu",
        "softplus",
        "addmm",
        "addmm_",
        "hardshrink",
        "softshrink",
    ]
    .contains(&declaration.name.as_str())
    {
        Some("params")
    } else if matches!(
        declaration.name.as_str(),
        "add" | "add_" | "addcmul" | "addcmul_" | "addcdiv" | "addcdiv_"
    ) {
        Some(if declaration.name.starts_with("addc") { "value" } else { "alpha" })
    } else if matches!(declaration.name.as_str(), "copy" | "copy_") {
        // Keep the existing hand-written copy methods and expose the full ATen overloads.
        Some("non_blocking")
    } else if matches!(
        declaration.operator_name.as_str(),
        "_foreach_clone" | "clone" | "is_contiguous"
    ) && declaration.arguments.iter().any(|arg| arg.dynamic_type == "at::MemoryFormat")
    {
        Some("memory_format")
    } else if !matches!(declaration.name.as_str(), "normal" | "normal_out")
        && declaration.arguments.iter().any(|a| a.dynamic_type == "at::Generator" && a.has_default)
    {
        Some("generator")
    } else {
        None
    };
    let expanded = option.and_then(|option| lower(declaration.clone(), Some(option)));
    lower(declaration, None).into_iter().chain(expanded)
}

fn lower(declaration: Declaration, expanded: Option<&str>) -> Option<Operator> {
    if declaration.deprecated
        || (EXCLUDED_FUNCTIONS.contains(&declaration.name.as_str())
            && !(expanded == Some("non_blocking")
                || expanded == Some("memory_format")
                    && matches!(declaration.name.as_str(), "clone" | "is_contiguous")))
        || EXCLUDED_PREFIXES.iter().any(|prefix| declaration.name.starts_with(prefix))
        || (![
            "_flash_attention_forward",
            "_cudnn_attention_forward",
            "_efficient_attention_forward",
            "_jagged_to_padded_dense_forward",
            "_padded_dense_to_jagged_forward",
        ]
        .contains(&declaration.name.as_str())
            && EXCLUDED_SUFFIXES.iter().any(|suffix| declaration.name.ends_with(suffix)))
    {
        return None;
    }

    let call = if declaration.method_of.contains(&MethodOf::Namespace) {
        // The torch factory overload hides the tensor overloads in namespace at.
        match declaration.name.as_str() {
            "normal" | "normal_out" => CallTarget::AtNamespace,
            _ => CallTarget::TorchNamespace,
        }
    } else if declaration.method_of.contains(&MethodOf::Tensor) {
        CallTarget::TensorMethod
    } else {
        return None;
    };

    let transport = match declaration.returns.as_slice() {
        [] => ReturnTransport::Void,
        values if values.iter().all(|value| value.dynamic_type == "at::Tensor") => {
            ReturnTransport::OwnedTensorArray(values.len())
        }
        [value] => match value.dynamic_type.as_str() {
            "bool" => ReturnTransport::Direct(ScalarReturn::Bool),
            "int64_t" => ReturnTransport::Direct(ScalarReturn::Int64),
            "double" => ReturnTransport::Direct(ScalarReturn::Double),
            "at::ScalarType" => ReturnTransport::Direct(ScalarReturn::Kind),
            "at::QScheme" => ReturnTransport::Direct(ScalarReturn::QScheme),
            "at::TensorList" | "dynamic_type: const c10::List<c10::optional<Tensor>> &" => {
                ReturnTransport::OwnedTensorList
            }
            _ => return None,
        },
        values => {
            let fields = values
                .iter()
                .map(|value| match value.dynamic_type.as_str() {
                    "at::Tensor" => Some(ReturnItem::OwnedTensor),
                    "at::TensorList" => Some(ReturnItem::OwnedTensorList),
                    "int64_t" | "c10::SymInt" => Some(ReturnItem::Int64),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?;
            ReturnTransport::Tuple(fields)
        }
    };

    let returns = ReturnPlan {
        transport,
        aliases: declaration.returns.into_iter().map(|value| value.alias).collect(),
    };

    let explicit_scalars = WITH_OPTIONAL_SCALAR_ARGS.contains(&declaration.name.as_str())
        || declaration.name.starts_with("_foreach_")
        || declaration.name.starts_with("linalg_vector_norm")
        || declaration.name.starts_with("linalg_matrix_norm")
        || matches!(
            declaration.name.as_str(),
            "linalg__powsum" | "gradient" | "_sparse_semi_structured_addmm"
        )
        || matches!(expanded, Some("params" | "generator" | "alpha" | "value"));
    let mut arguments = Vec::new();
    for arg in declaration.arguments {
        let default = arg.has_default;
        let ty = match BindingType::parse(&arg.dynamic_type, arg.is_nullable) {
            Some(ty)
                if default
                    && match ty {
                        BindingType::Scalar => !arg.is_nullable && !explicit_scalars,
                        BindingType::TensorOptions => {
                            NO_TENSOR_OPTIONS.contains(&declaration.name.as_str())
                        }
                        BindingType::MemoryFormat | BindingType::RequiredMemoryFormat => {
                            expanded != Some("memory_format")
                        }
                        BindingType::Generator => {
                            expanded != Some("generator")
                                && !matches!(declaration.name.as_str(), "normal" | "normal_out")
                        }
                        _ => false,
                    } =>
            {
                arguments.push(ArgumentPlan {
                    source: arg.source,
                    passing: ArgumentPassing::CppDefault,
                });
                continue;
            }
            Some(BindingType::Scalar) if arg.is_nullable && declaration.name == "gradient" => {
                BindingType::ScalarOption
            }
            Some(BindingType::Bool)
                if arg.is_nullable
                    && (declaration.name.starts_with("_nested_tensor_from_tensor_list")
                        || declaration.name == "_backward") =>
            {
                BindingType::BoolOption
            }
            Some(BindingType::Device)
                if arg.is_nullable
                    && declaration.name.starts_with("_nested_tensor_from_tensor_list") =>
            {
                BindingType::DeviceOption
            }
            Some(ty) => ty,
            None if default => {
                arguments.push(ArgumentPlan {
                    source: arg.source,
                    passing: ArgumentPassing::UnsupportedCppDefault,
                });
                continue;
            }
            None => return None,
        };
        let name = match (arg.name.as_str(), ty) {
            ("self", BindingType::Scalar) => "self_scalar".into(),
            ("tensor", BindingType::Tensor) if declaration.name == "result_type" => {
                "input_tensor".into()
            }
            ("self", BindingType::TensorList) => "tensors".into(),
            // The old YAML 1.1 parser interpreted N as false and emitted n.
            ("N", _) => "n".into(),
            _ => arg.name,
        };
        arguments.push(ArgumentPlan {
            source: arg.source,
            passing: ArgumentPassing::Explicit(Arg { name, ty, access: arg.access }),
        });
    }

    let name: String = match declaration.operator_name.to_ascii_lowercase().as_str() {
        "copy" if declaration.name == "copy_out" => "copy_out".into(),
        "scatter_reduce" => "_scatter_reduce".into(),
        "scatter_reduce_" => "_scatter_reduce_".into(),
        "_slow_conv2d_backward" if declaration.name == "_slow_conv2d_backward" => {
            "_slow_conv2d_backward_output_mask".into()
        }
        "lstm_mps_backward" if declaration.name == "lstm_mps_backward" => {
            "lstm_mps_backward_functional".into()
        }
        other => other.into(),
    };
    let overload = declaration.overload_name.to_ascii_lowercase();
    let (name, overload) = if let Some(suffix) = expanded {
        let (base, ending) =
            if let Some(base) = name.strip_suffix('_') { (base, "_") } else { (name.as_str(), "") };
        let overload = if overload.is_empty() || overload == suffix {
            String::new()
        } else {
            format!("_{overload}")
        };
        (format!("{base}{overload}_with_{suffix}{ending}"), String::new())
    } else {
        (name, overload)
    };
    Some(Operator {
        name,
        overload,
        function: Function {
            prefixed: PREFIXED_FUNCTIONS.contains(&declaration.name.as_str()),
            name: declaration.name,
            arguments,
            returns,
            call,
        },
    })
}
fn methods() -> impl Iterator<Item = Operator> {
    use BindingType::*;
    [
        ("grad", None),
        ("set_requires_grad", Some(("r", Bool))),
        ("toType", Some(("scalar_type", ScalarType))),
        ("to", Some(("device", Device))),
    ]
    .into_iter()
    .map(|(name, arg)| Operator {
        name: name.to_ascii_lowercase(),
        overload: "".into(),
        function: Function {
            name: name.into(),
            arguments: std::iter::once(("self", Tensor))
                .chain(arg)
                .map(|(name, ty)| Arg { name: name.into(), ty, access: Access::Unknown }.into())
                .collect(),
            returns: ReturnTransport::OwnedTensorArray(1).into(),
            call: CallTarget::TensorMethod,
            prefixed: false,
        },
    })
}

pub(crate) fn functions(
    yaml: &str,
) -> Result<BTreeMap<String, Function>, Box<dyn std::error::Error>> {
    let declarations: Vec<Declaration> = schema::parse(yaml)?;
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for op in methods().chain(declarations.into_iter().flat_map(variants)) {
        op.function
            .returns
            .verify(&op.function.arguments)
            .map_err(|error| format!("{} (overload {:?}): {error}", op.name, op.overload))?;
        groups.entry(op.name).or_default().push((op.overload, op.function));
    }

    let mut functions = BTreeMap::new();
    for (operator, mut group) in groups {
        let single = group.len() == 1;
        let has_base = group.iter().any(|(overload, _)| overload.is_empty());
        // The stable sort preserves declaration order for equally ranked overloads.
        group.sort_by_key(|(_, f)| (f.name.len(), f.args().count()));
        for (index, (overload, function)) in group.into_iter().enumerate() {
            let name = if single || overload.is_empty() || (index == 0 && !has_base) {
                operator.clone()
            } else if operator.ends_with('_') {
                format!("{operator}{overload}_")
            } else {
                format!("{operator}_{overload}")
            };
            match functions.entry(name) {
                Entry::Vacant(entry) => {
                    entry.insert(function);
                }
                Entry::Occupied(entry) => {
                    return Err(format!("duplicate operator name: {}", entry.key()).into())
                }
            }
        }
    }
    Ok(functions)
}

#[cfg(test)]
mod tests {
    use super::{functions, ArgumentPassing, ReturnItem, ReturnTransport};
    use crate::schema::ReturnAlias;

    #[test]
    fn keeps_defaulted_alpha_and_explicit_alpha_linked_to_the_same_source() {
        let fixture = r#"
- name: add
  operator_name: add
  overload_name: Tensor
  deprecated: false
  method_of: [namespace]
  schema_string: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  - {name: other, dynamic_type: "at::Tensor"}
  - {name: alpha, dynamic_type: "at::Scalar", default: 1}
  returns:
  - {dynamic_type: "at::Tensor"}
"#;
        let bindings = functions(fixture).unwrap();
        let base = &bindings["add"];
        let expanded = &bindings["add_tensor_with_alpha"];
        let default_alpha = &base.arguments[2];
        let explicit_alpha = &expanded.arguments[2];
        assert_eq!(default_alpha.source, explicit_alpha.source);
        assert!(matches!(default_alpha.passing, ArgumentPassing::CppDefault));
        assert!(matches!(
            &explicit_alpha.passing,
            ArgumentPassing::Explicit(arg) if arg.name == "alpha"
        ));
        assert!(base.args().map(|arg| arg.name.as_str()).eq(["self", "other"]));
        assert!(expanded.args().map(|arg| arg.name.as_str()).eq(["self", "other", "alpha"]));
    }

    #[test]
    fn keeps_aliases_and_handle_transfers_independent_in_mixed_returns() {
        let fixture = r#"
- name: example_out
  operator_name: example
  overload_name: out
  deprecated: false
  method_of: [namespace]
  schema_string: aten::example.out(Tensor(b) self, *, Tensor(a!) out) -> (Tensor(a!), Tensor(b)[], int)
  arguments:
  - {name: out, dynamic_type: "at::Tensor"}
  - {name: self, dynamic_type: "at::Tensor"}
  returns:
  - {dynamic_type: "at::Tensor"}
  - {dynamic_type: "at::TensorList"}
  - {dynamic_type: "int64_t"}
"#;
        let bindings = functions(fixture).unwrap();
        let function = &bindings["example"];
        let plan = &function.returns;
        assert!(matches!(
            &plan.transport,
            ReturnTransport::Tuple(fields)
                if matches!(fields.as_slice(), [ReturnItem::OwnedTensor, ReturnItem::OwnedTensorList, ReturnItem::Int64])
        ));
        let [ReturnAlias::MayAlias(out), ReturnAlias::MayAlias(input), ReturnAlias::Unannotated] =
            plan.aliases.as_slice()
        else {
            panic!("unexpected aliases: {:?}", plan.aliases);
        };
        assert_eq!(out.len(), 1);
        assert_eq!(input.len(), 1);
        assert!(function.arguments[0].source.contains(out[0]));
        assert!(function.arguments[1].source.contains(input[0]));
    }
}
