//! Binding IR shared by the ATen and Rust API generators.

use crate::codegen::schema::{Access, ParameterSource, ReturnAlias};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BindingType {
    Bool,
    BoolArray(usize),
    BoolOption,
    DeviceIndex,
    DeviceOption,
    Storage,
    MemoryFormat,
    RequiredMemoryFormat,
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
    ScalarOption,
    ScalarList,
    ScalarType,
    ScalarTypeOption,
    Device,
    Str,
    Layout,
    LayoutOption,
}

impl BindingType {
    pub(crate) fn parse(ty: &str, nullable: bool) -> Option<Self> {
        use BindingType::*;
        Some(match ty.to_ascii_lowercase().as_str() {
            "bool" => Bool,
            "at::memoryformat" if nullable => MemoryFormat,
            "at::memoryformat" => RequiredMemoryFormat,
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
            "at::deviceindex" => DeviceIndex,
            "at::storage" => Storage,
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
    pub access: Access,
    pub name: String,
    pub ty: BindingType,
}

#[derive(Clone, Copy)]
pub(crate) enum ReturnItem {
    OwnedTensor,
    OwnedTensorList,
    Int64,
}

impl ReturnItem {
    pub(crate) fn transfers_handle(self) -> bool {
        matches!(self, Self::OwnedTensor | Self::OwnedTensorList)
    }
}

pub(crate) enum ReturnTransport {
    Void,
    OwnedTensorArray(usize),
    OwnedTensorList,
    OwnedScalar,
    Tuple(Vec<ReturnItem>),
    Direct(ScalarReturn),
}

pub(crate) enum ScalarReturn {
    Bool,
    Int64,
    Double,
    Kind,
    QScheme,
}

#[derive(Default)]
pub(crate) enum RustReturn {
    #[default]
    Transport,
    CheckedUsize,
}

/// Return paths identify who releases each handle. Dispatcher aliases describe
/// storage relationships independently of the transfer of those handles.
pub(crate) struct ReturnPlan {
    pub transport: ReturnTransport,
    pub aliases: Vec<ReturnAlias>,
    pub rust: RustReturn,
}

impl ReturnTransport {
    fn arity(&self) -> usize {
        match self {
            Self::Void => 0,
            Self::OwnedTensorArray(arity) => *arity,
            Self::Tuple(fields) => fields.len(),
            _ => 1,
        }
    }
}

impl From<ReturnTransport> for ReturnPlan {
    fn from(transport: ReturnTransport) -> Self {
        let aliases = vec![ReturnAlias::Unknown; transport.arity()];
        Self { transport, aliases, rust: RustReturn::Transport }
    }
}

impl ReturnPlan {
    pub(crate) fn verify(&self, arguments: &[ArgumentPlan]) -> Result<(), &'static str> {
        if matches!(self.rust, RustReturn::CheckedUsize)
            && !matches!(self.transport, ReturnTransport::Direct(ScalarReturn::Int64))
        {
            return Err("checked usize return requires a signed 64-bit ABI value");
        }
        if self.transport.arity() != self.aliases.len() {
            return Err("return transport and alias arity differ");
        }
        for alias in &self.aliases {
            if let ReturnAlias::MayAlias(inputs) = alias
                && !inputs.iter().all(|id| arguments.iter().any(|arg| arg.source.contains(*id)))
            {
                return Err("return aliases an unbound dispatcher parameter");
            }
        }
        Ok(())
    }
}

pub(crate) struct Function {
    pub name: String,
    /// Full C++ parameter order, including arguments omitted from the bridge.
    pub arguments: Vec<ArgumentPlan>,
    pub dispatcher_arity: Option<usize>,
    pub returns: ReturnPlan,
    pub call: CallTarget,
    pub prefixed: bool,
    pub rust_doc: Option<String>,
    pub overload_probe: Option<OverloadProbe>,
}

/// Exact C++ return type for an overload checked against LibTorch headers.
pub(crate) struct OverloadProbe {
    pub result: String,
}

pub(crate) struct ArgumentPlan {
    pub cpp_type: String,
    pub source: ParameterSource,
    pub has_cpp_default: bool,
    pub passing: ArgumentPassing,
}

pub(crate) enum ArgumentPassing {
    Explicit(Arg),
    CppDefault,
    UnsupportedCppDefault,
}

impl From<Arg> for ArgumentPlan {
    fn from(arg: Arg) -> Self {
        Self {
            cpp_type: String::new(),
            source: ParameterSource::Legacy,
            has_cpp_default: false,
            passing: ArgumentPassing::Explicit(arg),
        }
    }
}

impl Function {
    /// Check the schema-to-call contract before lowering to ABI slots.
    pub(crate) fn verify(&self) -> Result<(), String> {
        if matches!(self.call, CallTarget::TensorMethod)
            && !self
                .arguments
                .first()
                .and_then(ArgumentPlan::explicit)
                .is_some_and(|arg| arg.ty == BindingType::Tensor)
        {
            return Err("C++ method requires a leading tensor handle".into());
        }

        let mut covered = self.dispatcher_arity.map(|arity| vec![false; arity]);
        let mut omitted = false;
        for (index, argument) in self.arguments.iter().enumerate() {
            let parameter = || format!("C++ parameter #{}", index + 1);
            match (&mut covered, argument.source) {
                (None, ParameterSource::Legacy) => {}
                (Some(covered), source) if source != ParameterSource::Legacy => {
                    for id in source.ids() {
                        let seen = covered.get_mut(id.0).ok_or_else(|| {
                            format!(
                                "{}: dispatcher parameter #{} is out of range",
                                parameter(),
                                id.0 + 1
                            )
                        })?;
                        if std::mem::replace(seen, true) {
                            return Err(format!(
                                "{}: dispatcher parameter #{} is bound more than once",
                                parameter(),
                                id.0 + 1
                            ));
                        }
                    }
                }
                _ => {
                    return Err(format!(
                        "{}: source disagrees with dispatcher schema presence",
                        parameter()
                    ));
                }
            }
            if let Some(arg) = argument.explicit() {
                if omitted {
                    return Err(format!("parameter {} follows an omitted C++ default", arg.name));
                }
                if self.dispatcher_arity.is_some()
                    && (arg.ty == BindingType::TensorOptions)
                        != matches!(argument.source, ParameterSource::TensorOptions { .. })
                {
                    return Err(format!(
                        "{}: TensorOptions requires a grouped dispatcher source",
                        arg.name
                    ));
                }
            } else {
                if !argument.has_cpp_default {
                    return Err(format!("{}: cannot omit a required C++ parameter", parameter()));
                }
                omitted = true;
            }
        }
        if let Some(index) = covered.as_ref().and_then(|ids| ids.iter().position(|seen| !seen)) {
            return Err(format!("dispatcher parameter #{} is not bound", index + 1));
        }
        self.returns.verify(&self.arguments).map_err(str::to_owned)
    }

    /// Parameters emitted in the order of the C++ signature.
    pub(crate) fn args(&self) -> impl Iterator<Item = &Arg> {
        self.arguments.iter().filter_map(ArgumentPlan::explicit)
    }
}

impl ArgumentPlan {
    fn explicit(&self) -> Option<&Arg> {
        match &self.passing {
            ArgumentPassing::Explicit(arg) => Some(arg),
            ArgumentPassing::CppDefault | ArgumentPassing::UnsupportedCppDefault => None,
        }
    }
}

/// Which ATen C++ API signature the shim calls.
pub(crate) enum CallTarget {
    TensorMethod,
    TorchNamespace,
    AtNamespace,
}
