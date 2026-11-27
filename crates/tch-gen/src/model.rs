const EXCLUDED_FUNCTIONS: &[&str] = &[
    "multi_margin_loss",
    "multi_margin_loss_out",
    "log_softmax_backward_data",
    "softmax_backward_data",
    "clone",
    "copy",
    "copy_out",
    "copy_",
    "conv_transpose2d_backward_out",
    "conv_transpose3d_backward_out",
    "slow_conv_transpose2d_backward_out",
    "slow_conv_transpose3d_backward_out",
    "slow_conv3d_backward_out",
    "normal",
    "_cufft_set_plan_cache_max_size",
    "_cufft_clear_plan_cache",
    "backward",
    "_amp_non_finite_check_and_unscale_",
    "_cummin_helper",
    "_cummax_helper",
    "retain_grad",
    "_validate_sparse_coo_tensor_args",
    "_sparse_semi_structured_addmm",
    "_backward",
    "size",
    "stride",
    "_assert_async",
    "gradient",
    "linalg_vector_norm",
    "linalg_vector_norm_out",
    "linalg_matrix_norm",
    "linalg_matrix_norm_out",
    "linalg__powsum",
    "normal_out",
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

const WITH_OPTIONAL_SCALAR_ARGS: &[&str] = &["arange", "baddbmm"];

const EXCLUDED_PREFIXES: &[&str] =
    &["_thnn_", "_th_", "thnn_", "th_", "_nested_tensor", "sym_", "fbgemm_"];

const EXCLUDED_SUFFIXES: &[&str] = &["_forward", "_forward_out"];

use serde::Deserialize;
use std::collections::{btree_map::Entry, BTreeMap};

#[derive(Clone, Deserialize)]
struct Declaration {
    name: String,
    operator_name: String,
    overload_name: String,
    deprecated: bool,
    method_of: Vec<String>,
    arguments: Vec<DeclarationArg>,
    returns: Vec<ReturnType>,
}

#[derive(Clone, Deserialize)]
struct DeclarationArg {
    name: String,
    dynamic_type: String,
    #[serde(default)]
    is_nullable: bool,
    #[serde(default, rename = "default", deserialize_with = "present")]
    has_default: bool,
}

fn present<'de, D: serde::Deserializer<'de>>(value: D) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(value).map(|_| true)
}

#[derive(Deserialize, Clone)]
struct ReturnType {
    dynamic_type: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Type {
    Bool,
    BoolArray(usize),
    MemoryFormat,
    Generator,
    Stream,
    Int64,
    Int64Option,
    Double,
    DoubleOption,
    Tensor,
    TensorOption,
    IntList,
    IntListOption,
    DoubleList,
    TensorOptList,
    TensorList,
    TensorOptions,
    Scalar,
    ScalarList,
    ScalarType,
    ScalarTypeOption,
    Device,
    Str,
    Layout,
    LayoutOption,
}

impl Type {
    fn parse(ty: &str, nullable: bool) -> Option<Self> {
        use Type::*;
        Some(match ty.to_ascii_lowercase().as_str() {
            "bool" => Bool,
            "at::memoryformat" if nullable => MemoryFormat,
            "at::generator" if nullable => Generator,
            "at::stream" => Stream,
            ty if ty.starts_with("::std::array<bool,") => {
                let len = ty
                    .strip_prefix("::std::array<bool,")?
                    .strip_suffix('>')?
                    .trim()
                    .parse()
                    .ok()?;
                BoolArray(len)
            }
            "int64_t" if nullable => Int64Option,
            "int64_t" => Int64,
            "double" if nullable => DoubleOption,
            "double" => Double,
            "at::tensor" if nullable => TensorOption,
            "at::tensor" => Tensor,
            "at::tensoroptions" => TensorOptions,
            "at::intarrayref" if nullable => IntListOption,
            "at::intarrayref" => IntList,
            "at::arrayref<double>" => DoubleList,
            "const c10::list<::std::optional<at::tensor>> &"
            | "const c10::list<c10::optional<at::tensor>> &" => TensorOptList,
            "const at::itensorlistref &" | "at::tensorlist" => TensorList,
            "at::device" => Device,
            "const at::scalar &" | "at::scalar" => Scalar,
            "at::arrayref<at::scalar>" => ScalarList,
            "at::scalartype" if nullable => ScalarTypeOption,
            "at::scalartype" => ScalarType,
            "c10::string_view" => Str,
            "at::layout" if nullable => LayoutOption,
            "at::layout" => Layout,
            _ => return None,
        })
    }
}

pub(crate) struct Arg {
    pub name: String,
    pub ty: Type,
}

#[derive(Clone, Copy)]
pub(crate) enum ReturnItem {
    Tensor,
    TensorList,
    Int64,
}

#[derive(Clone)]
pub(crate) enum Returns {
    Void,
    Fixed(usize),
    Dynamic,
    Tuple(Vec<ReturnItem>),
    Bool,
    Int64,
    Double,
}

pub(crate) struct Function {
    pub name: String,
    pub args: Vec<Arg>,
    pub returns: Returns,
    pub method: bool,
    pub prefixed: bool,
}

struct Operator {
    name: String,
    overload: String,
    function: Function,
}

impl Declaration {
    fn variants(self) -> impl Iterator<Item = Operator> {
        let option = if ["celu", "elu", "hardtanh", "leaky_relu", "softplus"]
            .contains(&self.name.as_str())
        {
            Some("params")
        } else if self.operator_name == "_foreach_clone" {
            Some("memory_format")
        } else if self.arguments.iter().any(|a| a.dynamic_type == "at::Generator" && a.has_default)
        {
            Some("generator")
        } else {
            None
        };
        let expanded = option.and_then(|option| self.clone().operator(Some(option)));
        self.operator(None).into_iter().chain(expanded)
    }

    fn operator(self, expanded: Option<&str>) -> Option<Operator> {
        if self.deprecated
            || EXCLUDED_FUNCTIONS.contains(&self.name.as_str())
            || EXCLUDED_PREFIXES.iter().any(|prefix| self.name.starts_with(prefix))
            || (![
                "_flash_attention_forward",
                "_cudnn_attention_forward",
                "_efficient_attention_forward",
            ]
            .contains(&self.name.as_str())
                && EXCLUDED_SUFFIXES.iter().any(|suffix| self.name.ends_with(suffix)))
        {
            return None;
        }

        let method = if self.method_of.iter().any(|kind| kind == "namespace") {
            false
        } else if self.method_of.iter().any(|kind| kind == "Tensor") {
            true
        } else {
            return None;
        };

        let returns = match self.returns.as_slice() {
            [] => Returns::Void,
            values if values.iter().all(|value| value.dynamic_type == "at::Tensor") => {
                Returns::Fixed(values.len())
            }
            [value] => match value.dynamic_type.as_str() {
                "bool" => Returns::Bool,
                "int64_t" => Returns::Int64,
                "double" => Returns::Double,
                "at::TensorList" | "dynamic_type: const c10::List<c10::optional<Tensor>> &" => {
                    Returns::Dynamic
                }
                _ => return None,
            },
            values
                if self.name.starts_with("_fused_adam")
                    || self.name.starts_with("_fused_adagrad")
                    || self.name.starts_with("_fused_sgd")
                    || self.name.starts_with("_amp_foreach")
                    || self.name.contains("attention") =>
            {
                let fields = values
                    .iter()
                    .map(|value| match value.dynamic_type.as_str() {
                        "at::Tensor" => Some(ReturnItem::Tensor),
                        "at::TensorList" => Some(ReturnItem::TensorList),
                        "int64_t" | "c10::SymInt" => Some(ReturnItem::Int64),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()?;
                Returns::Tuple(fields)
            }
            _ => return None,
        };

        let explicit_scalars = WITH_OPTIONAL_SCALAR_ARGS.contains(&self.name.as_str())
            || self.name.starts_with("_foreach_")
            || matches!(expanded, Some("params" | "generator"));
        let mut args = Vec::new();
        for arg in self.arguments {
            let default = arg.has_default;
            let ty = match Type::parse(&arg.dynamic_type, arg.is_nullable) {
                Some(Type::Scalar) if default && !arg.is_nullable && !explicit_scalars => continue,
                Some(Type::TensorOptions)
                    if default && NO_TENSOR_OPTIONS.contains(&self.name.as_str()) =>
                {
                    continue
                }
                Some(Type::MemoryFormat) if expanded != Some("memory_format") => continue,
                Some(Type::Generator) if default && expanded != Some("generator") => continue,
                Some(Type::BoolArray(_))
                    if self.name != "_scaled_dot_product_efficient_attention_backward" =>
                {
                    if default {
                        continue;
                    }
                    return None;
                }
                Some(ty) => ty,
                None if default => continue,
                None => return None,
            };
            let name = match (arg.name.as_str(), ty) {
                ("self", Type::Scalar) => "self_scalar".into(),
                ("self", Type::TensorList) => "tensors".into(),
                // The old YAML 1.1 parser interpreted N as false and emitted n.
                ("N", _) => "n".into(),
                _ => arg.name,
            };
            args.push(Arg { name, ty });
        }

        let name: String = match self.operator_name.to_ascii_lowercase().as_str() {
            "scatter_reduce" => "_scatter_reduce".into(),
            "scatter_reduce_" => "_scatter_reduce_".into(),
            other => other.into(),
        };
        let overload = self.overload_name.to_ascii_lowercase();
        let (name, overload) = if let Some(suffix) = expanded {
            let (base, ending) = if let Some(base) = name.strip_suffix('_') {
                (base, "_")
            } else {
                (name.as_str(), "")
            };
            let overload = if overload.is_empty() { String::new() } else { format!("_{overload}") };
            (format!("{base}{overload}_with_{suffix}{ending}"), String::new())
        } else {
            (name, overload)
        };
        Some(Operator {
            name,
            overload,
            function: Function {
                prefixed: PREFIXED_FUNCTIONS.contains(&self.name.as_str()),
                name: self.name,
                args,
                returns,
                method,
            },
        })
    }
}

fn methods() -> impl Iterator<Item = Operator> {
    use Type::*;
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
            args: std::iter::once(("self", Tensor))
                .chain(arg)
                .map(|(name, ty)| Arg { name: name.into(), ty })
                .collect(),
            returns: Returns::Fixed(1),
            method: true,
            prefixed: false,
        },
    })
}

pub(crate) fn functions(
    yaml: &str,
) -> Result<BTreeMap<String, Function>, Box<dyn std::error::Error>> {
    let declarations: Vec<Declaration> = serde_yaml::from_str(yaml)?;
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for op in methods().chain(declarations.into_iter().flat_map(Declaration::variants)) {
        groups.entry(op.name).or_default().push((op.overload, op.function));
    }

    let mut functions = BTreeMap::new();
    for (operator, mut group) in groups {
        let single = group.len() == 1;
        let has_base = group.iter().any(|(overload, _)| overload.is_empty());
        // The stable sort preserves declaration order for equally ranked overloads.
        group.sort_by_key(|(_, f)| (f.name.len(), f.args.len()));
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
