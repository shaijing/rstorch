//! Select supported operators, plan public variants and resolve overload names.

use super::audit::{Decision, Reason, Record, Skip};
use crate::codegen::model::{
    Arg, ArgumentPassing, ArgumentPlan, BindingType, CallTarget, Function, OverloadProbe,
    ReturnItem, ReturnPlan, ReturnTransport, ScalarReturn,
};
use crate::codegen::rules::{
    self, Binding, Candidate, DefaultArgument, DefaultArgumentPolicy, RulePipeline,
};
use crate::codegen::schema::{self, Access, Declaration, MethodOf};
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};
use std::fmt::Write as _;

struct Operator {
    record: Option<usize>,
    name: String,
    overload: String,
    dispatcher: (String, String),
    // Keep overload naming independent of arguments exposed solely to preserve
    // C++ call positions after applying the default-argument policy.
    policy_arity: usize,
    function: Function,
}

fn variants(
    declaration: Declaration,
    pipeline: &RulePipeline,
    report: &mut Option<&mut String>,
    mut records: Option<&mut Vec<Record>>,
) -> Result<Vec<Operator>, String> {
    if declaration.dispatcher_arity.is_none()
        && let Some(report) = report.as_deref_mut()
    {
        writeln!(
            report,
            "{}\t{}\tbase\tunchecked\t\t\tlegacy declaration without dispatcher schema",
            declaration.operator_name, declaration.overload_name
        )
        .unwrap();
    }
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
        && declaration
            .arguments
            .iter()
            .any(|a| a.dynamic_type == "at::Generator" && a.default.is_some())
    {
        Some("generator")
    } else {
        None
    };
    let mut operators = Vec::new();
    for expanded in [None].into_iter().chain(option.map(Some)) {
        let mut row = if records.is_some() {
            Some(Record::new(
                &declaration.operator_name,
                &declaration.overload_name,
                expanded,
                Some(&declaration),
            )?)
        } else {
            None
        };
        let mut defaults = (report.is_some() || row.is_some()).then(Vec::new);
        let mut result =
            lower(declaration.clone(), expanded, pipeline, defaults.as_mut(), row.as_mut());
        if let Ok(operator) = &mut result {
            let identity = || format!("{} (overload {:?})", operator.name, operator.overload);
            rules::verify(&operator.function)
                .map_err(|error| format!("{}: {error}", identity()))?;
            pipeline.run(Binding {
                operator: &declaration.operator_name,
                overload: &declaration.overload_name,
                variant: expanded,
                generated_name: &mut operator.name,
                function: &mut operator.function,
            })?;
        }
        if let (Some(records), Some(mut row)) = (records.as_deref_mut(), row) {
            match &mut result {
                Ok(op) => {
                    op.record = Some(records.len());
                    for (name, ty, reason) in defaults.iter().flatten() {
                        row.omitted(name, ty, reason);
                    }
                }
                Err(Skip(reason, message)) => {
                    row.decision = Decision::Skipped;
                    row.reason = *reason;
                    row.detail = Some(message.clone());
                }
            }
            records.push(row);
        }
        if let Some(report) = report.as_deref_mut() {
            let identity = format!(
                "{}\t{}\t{}",
                declaration.operator_name,
                declaration.overload_name,
                expanded.unwrap_or("base")
            );
            match &result {
                Ok(_)
                    if !pipeline
                        .includes(&declaration.operator_name, &declaration.overload_name) =>
                {
                    writeln!(report, "{identity}\tfiltered\t\t\toperator selection manifest")
                        .unwrap();
                }
                Ok(operator) => {
                    writeln!(
                        report,
                        "{identity}\tselected\t\t\t{}",
                        operator.function.cpp_overload()
                    )
                    .unwrap();
                    for (parameter, ty, reason) in defaults.into_iter().flatten() {
                        writeln!(report, "{identity}\tdefault\t{parameter}\t{ty}\t{reason}")
                            .unwrap();
                    }
                }
                Err(Skip(_, reason)) => {
                    writeln!(report, "{identity}\tskipped\t\t\t{reason}").unwrap()
                }
            }
        }
        operators.extend(result);
    }
    Ok(operators)
}

fn lower(
    declaration: Declaration,
    expanded: Option<&str>,
    pipeline: &RulePipeline,
    mut defaults: Option<&mut Vec<(String, String, &'static str)>>,
    mut audit: Option<&mut Record>,
) -> Result<Operator, Skip> {
    if declaration.deprecated {
        return Err(Skip(Reason::Deprecated, "deprecated declaration".into()));
    }
    let candidate = Candidate {
        operator: &declaration.operator_name,
        overload: &declaration.overload_name,
        variant: expanded,
    };
    if !pipeline.select(&candidate, true, audit.as_deref_mut()) {
        return Err(Skip(Reason::Policy, "excluded by operator selection policy".into()));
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
        return Err(Skip(Reason::CallTarget, "no supported C++ call target".into()));
    };

    let probe = matches!(
        (declaration.name.as_str(), declaration.overload_name.as_str()),
        ("add", "Tensor") | ("randperm", "" | "generator")
    ) && matches!(call, CallTarget::TorchNamespace)
        && declaration.arguments.iter().all(|argument| argument.cpp_type.is_some());
    let overload_probe = match declaration.returns.as_slice() {
        [value] if probe => value.cpp_type.clone().map(|result| OverloadProbe { result }),
        _ => None,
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
            "const at::Scalar &" | "at::Scalar" => ReturnTransport::OwnedScalar,
            "at::TensorList" => ReturnTransport::OwnedTensorList,
            _ => {
                return Err(Skip(
                    Reason::ReturnType,
                    format!("unsupported return type {}", value.dynamic_type),
                ));
            }
        },
        values => {
            let fields = values
                .iter()
                .map(|value| match value.dynamic_type.as_str() {
                    "at::Tensor" => Ok(ReturnItem::OwnedTensor),
                    "at::TensorList" => Ok(ReturnItem::OwnedTensorList),
                    "int64_t" | "c10::SymInt" => Ok(ReturnItem::Int64),
                    _ => Err(Skip(
                        Reason::ReturnType,
                        format!("unsupported tuple return type {}", value.dynamic_type),
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?;
            ReturnTransport::Tuple(fields)
        }
    };

    let returns = ReturnPlan {
        rust: Default::default(),
        transport,
        aliases: declaration.returns.into_iter().map(|value| value.alias).collect(),
    };

    let explicit_scalars = declaration.name.starts_with("_foreach_")
        || declaration.name.starts_with("linalg_vector_norm")
        || declaration.name.starts_with("linalg_matrix_norm")
        || matches!(
            declaration.name.as_str(),
            "linalg__powsum" | "gradient" | "_sparse_semi_structured_addmm"
        )
        || matches!(expanded, Some("params" | "generator" | "alpha" | "value"));
    let has_tensor_self = declaration
        .arguments
        .iter()
        .any(|arg| arg.name == "self" && arg.dynamic_type == "at::Tensor" && !arg.is_nullable);
    let policies: Vec<_> = declaration
        .arguments
        .iter()
        .map(|arg| {
            if arg.default.is_some() {
                pipeline.default_argument_policy(
                    &candidate,
                    &DefaultArgument {
                        name: &arg.name,
                        dynamic_type: &arg.dynamic_type,
                        has_tensor_self,
                    },
                    audit.as_deref_mut(),
                )
            } else {
                DefaultArgumentPolicy::Inherit
            }
        })
        .collect();
    let mut arguments = Vec::new();
    let mut has_later_explicit = false;
    let mut policy_arity = 0;
    // C++ applies defaults only to a trailing suffix. Walk backwards so an
    // earlier, supported parameter is exposed if a later one must be passed.
    for (arg, policy) in declaration.arguments.into_iter().zip(policies).rev() {
        if has_later_explicit && policy == DefaultArgumentPolicy::Omit {
            return Err(Skip(
                Reason::NonTrailingDefault,
                format!("cannot omit non-trailing C++ default for {}", arg.name),
            ));
        }
        let default = arg.default.is_some() && policy != DefaultArgumentPolicy::Expose;
        let cpp_type = arg.cpp_type.unwrap_or_else(|| arg.dynamic_type.clone());
        let parsed = BindingType::parse(&arg.dynamic_type, arg.is_nullable);
        let prefers_default = default
            && (policy == DefaultArgumentPolicy::Omit
                || match parsed {
                    Some(BindingType::Scalar) => !arg.is_nullable && !explicit_scalars,
                    Some(BindingType::MemoryFormat | BindingType::RequiredMemoryFormat) => {
                        expanded != Some("memory_format")
                    }
                    Some(BindingType::Generator) => {
                        expanded != Some("generator")
                            && !matches!(declaration.name.as_str(), "normal" | "normal_out")
                    }
                    _ => false,
                });
        let ty = match parsed {
            Some(_) if prefers_default && !has_later_explicit => {
                arguments.push(ArgumentPlan {
                    cpp_type,
                    source: arg.source,
                    has_cpp_default: arg.default.is_some(),
                    passing: ArgumentPassing::CppDefault,
                });
                if let Some(defaults) = defaults.as_deref_mut() {
                    defaults.push((arg.name, arg.dynamic_type, "selection policy"));
                }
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
            None if default && !has_later_explicit => {
                arguments.push(ArgumentPlan {
                    cpp_type,
                    source: arg.source,
                    has_cpp_default: arg.default.is_some(),
                    passing: ArgumentPassing::UnsupportedCppDefault,
                });
                if let Some(defaults) = defaults.as_deref_mut() {
                    defaults.push((arg.name, arg.dynamic_type, "unsupported argument type"));
                }
                continue;
            }
            None if default => {
                return Err(Skip(
                    Reason::NonTrailingDefault,
                    format!(
                        "cannot omit non-trailing C++ default for {}: {}",
                        arg.name, arg.dynamic_type
                    ),
                ));
            }
            None => {
                return Err(Skip(
                    Reason::ArgumentType,
                    format!("unsupported required argument {}: {}", arg.name, arg.dynamic_type),
                ));
            }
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
            cpp_type,
            source: arg.source,
            has_cpp_default: arg.default.is_some(),
            passing: ArgumentPassing::Explicit(Arg { name, ty, access: arg.access }),
        });
        has_later_explicit = true;
        policy_arity += usize::from(!prefers_default);
    }
    arguments.reverse();
    if let Some(defaults) = defaults {
        defaults.reverse();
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
    let function = Function {
        prefixed: false,
        rust_doc: None,
        name: declaration.name,
        arguments,
        dispatcher_arity: declaration.dispatcher_arity,
        overload_probe,
        returns,
        call,
    };
    Ok(Operator {
        record: None,
        name,
        overload,
        dispatcher: (declaration.operator_name, declaration.overload_name),
        policy_arity,
        function,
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
        record: None,
        name: name.to_ascii_lowercase(),
        overload: "".into(),
        dispatcher: (name.to_ascii_lowercase(), String::new()),
        policy_arity: 1 + usize::from(arg.is_some()),
        function: Function {
            name: name.into(),
            dispatcher_arity: None,
            arguments: std::iter::once(("self", Tensor))
                .chain(arg)
                .map(|(name, ty)| Arg { name: name.into(), ty, access: Access::Unknown }.into())
                .collect(),
            returns: ReturnTransport::OwnedTensorArray(1).into(),
            call: CallTarget::TensorMethod,
            prefixed: false,
            rust_doc: None,
            overload_probe: None,
        },
    })
}

#[cfg(test)]
pub(crate) fn functions(
    yaml: &str,
) -> Result<BTreeMap<String, Function>, Box<dyn std::error::Error>> {
    functions_with_rules(yaml, &RulePipeline::default(), None)
}

pub(crate) fn functions_with_rules(
    yaml: &str,
    pipeline: &RulePipeline,
    report: Option<&mut String>,
) -> Result<BTreeMap<String, Function>, Box<dyn std::error::Error>> {
    collect(yaml, pipeline, report, None)
}

pub(super) fn collect(
    yaml: &str,
    pipeline: &RulePipeline,
    mut report: Option<&mut String>,
    mut records: Option<&mut Vec<Record>>,
) -> Result<BTreeMap<String, Function>, Box<dyn std::error::Error>> {
    let mut declarations = schema::parse(yaml)?;
    pipeline.prepare_declarations(&mut declarations)?;
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for mut op in methods() {
        rules::verify(&op.function).map_err(|error| format!("{}: {error}", op.name))?;
        pipeline.run(Binding {
            operator: &op.dispatcher.0,
            overload: &op.dispatcher.1,
            variant: None,
            generated_name: &mut op.name,
            function: &mut op.function,
        })?;
        if let Some(records) = records.as_deref_mut() {
            op.record = Some(records.len());
            records.push(Record::new(&op.dispatcher.0, &op.dispatcher.1, None, None)?);
        }
        if pipeline.selection.is_some()
            && let Some(report) = report.as_deref_mut()
        {
            if pipeline.includes(&op.dispatcher.0, &op.dispatcher.1) {
                writeln!(
                    report,
                    "{}\t\tbase\tselected\t\t\t{}",
                    op.name,
                    op.function.cpp_overload()
                )?;
            } else {
                writeln!(report, "{}\t\tbase\tfiltered\t\t\toperator selection manifest", op.name)?;
            }
        }
        groups.entry(op.name.clone()).or_default().push(op);
    }
    for declaration in declarations {
        for op in variants(declaration, pipeline, &mut report, records.as_deref_mut())? {
            groups.entry(op.name.clone()).or_default().push(op);
        }
    }

    if let Some(selection) = &pipeline.selection {
        let available: BTreeSet<_> =
            groups.values().flatten().map(|op| op.dispatcher.clone()).collect();
        selection.verify_available(&available)?;
    }

    let mut functions = BTreeMap::new();
    for (operator, mut group) in groups {
        let single = group.len() == 1;
        let has_base = group.iter().any(|op| op.overload.is_empty());
        // The stable sort preserves declaration order for equally ranked overloads.
        group.sort_by_key(|op| (op.function.name.len(), op.policy_arity));
        for (index, Operator { overload, dispatcher, function, record, .. }) in
            group.into_iter().enumerate()
        {
            let name = if single || overload.is_empty() || (index == 0 && !has_base) {
                operator.clone()
            } else if operator.ends_with('_') {
                format!("{operator}{overload}_")
            } else {
                format!("{operator}_{overload}")
            };
            let selected = pipeline.includes(&dispatcher.0, &dispatcher.1);
            if let (Some(records), Some(i)) = (records.as_deref_mut(), record) {
                records[i].finish(&name, &function, selected);
            }
            if !selected {
                continue;
            }
            match functions.entry(name) {
                Entry::Vacant(entry) => {
                    entry.insert(function);
                }
                Entry::Occupied(entry) => {
                    return Err(format!("duplicate operator name: {}", entry.key()).into());
                }
            }
        }
    }
    Ok(functions)
}

#[cfg(test)]
mod tests {
    use super::{ArgumentPassing, ReturnItem, ReturnTransport, functions};
    use crate::codegen::schema::ReturnAlias;

    const POSITIONAL_DEFAULTS: &str = r#"
- name: positional_defaults
  operator_name: positional_defaults
  overload_name: ''
  deprecated: false
  method_of: [namespace]
  schema_string: aten::positional_defaults(Tensor self, Scalar scale=1, bool flag=False, Scalar bias=0) -> Tensor
  arguments:
  - {name: self, dynamic_type: 'at::Tensor'}
  - {name: scale, dynamic_type: 'at::Scalar', default: 1}
  - {name: flag, dynamic_type: 'bool', default: false}
  - {name: bias, dynamic_type: 'at::Scalar', default: 0}
  returns:
  - {dynamic_type: 'at::Tensor'}
"#;

    #[test]
    fn only_omits_a_trailing_suffix_of_cpp_defaults() {
        let mut bindings = functions(POSITIONAL_DEFAULTS).unwrap();
        let function = bindings.get_mut("positional_defaults").unwrap();
        assert_eq!(function.cpp_call(), "torch::positional_defaults(*self, *scale, (bool)flag)");
        assert!(matches!(function.arguments[3].passing, ArgumentPassing::CppDefault));

        function.arguments[1].passing = ArgumentPassing::CppDefault;
        assert!(function.verify().unwrap_err().contains("follows an omitted C++ default"));
        function.arguments[0].passing = ArgumentPassing::CppDefault;
        assert!(function.verify().unwrap_err().contains("cannot omit a required C++ parameter"));

        let unsupported = POSITIONAL_DEFAULTS
            .replace("Scalar scale", "Dimname scale")
            .replace("'at::Scalar', default: 1", "'at::Dimname', default: 1");
        let report = super::RulePipeline::default().analyze(&unsupported).unwrap();
        assert!(report.contains("cannot omit non-trailing C++ default for scale: at::Dimname"));
    }

    #[test]
    fn verifies_dispatcher_coverage_including_omitted_arguments() {
        let mut bindings = functions(POSITIONAL_DEFAULTS).unwrap();
        let function = bindings.get_mut("positional_defaults").unwrap();
        let mut bias = function.arguments.pop().unwrap();
        assert_eq!(function.verify().unwrap_err(), "dispatcher parameter #4 is not bound");

        bias.source = function.arguments[2].source;
        function.arguments.push(bias);
        assert!(
            function
                .verify()
                .unwrap_err()
                .contains("dispatcher parameter #3 is bound more than once")
        );
    }

    #[test]
    fn rejects_abi_output_collisions() {
        // C++ and Rust can collide independently because Rust adds an underscore
        // to unexpanded inputs but not to the fixed output slot.
        for (name, diagnostic) in [("out__", "C++"), ("out_", "Rust")] {
            let collision = POSITIONAL_DEFAULTS.replace("self", name);
            let error = functions(&collision).err().unwrap().to_string();
            assert!(error.contains(&format!("duplicate {diagnostic} ABI slot out__")), "{error}");
        }
    }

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
        assert_eq!(base.cpp_overload(), "torch::add(at::Tensor, at::Tensor, at::Scalar [default])");
        assert_eq!(expanded.cpp_overload(), "torch::add(at::Tensor, at::Tensor, at::Scalar)");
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

    #[test]
    fn report_distinguishes_skips_and_defaulted_arguments() {
        let yaml = r#"
- name: example
  operator_name: example
  overload_name: Demo
  deprecated: false
  method_of: [namespace]
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  - {name: setting, dynamic_type: "Unknown", default: null}
  returns: []
- name: example
  operator_name: example
  overload_name: Required
  deprecated: false
  method_of: [namespace]
  arguments:
  - {name: setting, dynamic_type: "Unknown"}
  returns: []
- name: _thnn_example
  operator_name: _thnn_example
  overload_name: ""
  deprecated: false
  method_of: [Tensor]
  arguments: []
  returns: []
"#;
        let mut report = String::new();
        super::functions_with_rules(yaml, &super::RulePipeline::default(), Some(&mut report))
            .unwrap();
        assert!(
            report.contains(
                "example\tDemo\tbase\tdefault\tsetting\tUnknown\tunsupported argument type"
            )
        );
        assert!(report.contains(
            "example\tRequired\tbase\tskipped\t\t\tunsupported required argument setting: Unknown"
        ));
        assert!(
            report.contains(
                "_thnn_example\t\tbase\tskipped\t\t\texcluded by operator selection policy"
            )
        );
    }

    #[test]
    fn rejects_a_method_without_a_tensor_receiver_before_emission() {
        let yaml = r#"
- name: invalid
  operator_name: invalid
  overload_name: ""
  deprecated: false
  method_of: [Tensor]
  arguments:
  - {name: value, dynamic_type: "int64_t"}
  returns: []
"#;
        let error = functions(yaml).err().unwrap().to_string();
        assert!(error.contains("C++ method requires a leading tensor handle"));
    }
}
