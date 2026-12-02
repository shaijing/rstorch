//! Binding IR shared by the ATen and Rust API generators.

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
    pub name: String,
    pub ty: BindingType,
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
    Kind,
    QScheme,
}

pub(crate) struct Function {
    pub name: String,
    pub args: Vec<Arg>,
    pub returns: Returns,
    pub call: CallTarget,
    pub prefixed: bool,
}

/// Which ATen C++ API signature the shim calls.
pub(crate) enum CallTarget {
    TensorMethod,
    TorchNamespace,
    AtNamespace,
}
