//! The physical signature shared by the C++ shim and Rust FFI.

use crate::model::{BindingType, Function, ReturnItem, ReturnTransport, ScalarReturn};
use std::fmt::Write as _;

#[derive(Clone, Copy)]
enum AbiType {
    Void,
    CInt,
    I8,
    Byte,
    I64,
    F64,
    Tensor,
    Scalar,
    Storage,
    Generator,
    Stream,
    TensorArray,
    TensorListOut,
    I64Out,
    ConstBytes,
    StringData,
    I64Data,
    F64Data,
    TensorData,
    ScalarData,
}

impl AbiType {
    fn cpp(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::CInt => "int",
            Self::I8 => "int8_t",
            Self::Byte => "uint8_t",
            Self::I64 => "int64_t",
            Self::F64 => "double",
            Self::Tensor => "tensor",
            Self::Scalar => "scalar",
            Self::Storage => "storage",
            Self::Generator => "generator",
            Self::Stream => "torch_stream",
            Self::TensorArray => "tensor *",
            Self::TensorListOut => "tensor **",
            Self::I64Out => "int64_t *",
            Self::ConstBytes => "const uint8_t *",
            Self::StringData => "char*",
            Self::I64Data => "int64_t *",
            Self::F64Data => "double *",
            Self::TensorData => "tensor *",
            Self::ScalarData => "const scalar *",
        }
    }

    fn rust(self) -> &'static str {
        match self {
            Self::Void => "()",
            Self::CInt => "c_int",
            Self::I8 | Self::Byte => "i8",
            Self::I64 => "i64",
            Self::F64 => "f64",
            Self::Tensor => "*mut CTensor",
            Self::Scalar => "*mut C_scalar",
            Self::Storage => "*const C_storage",
            Self::Generator => "*mut C_generator",
            Self::Stream => "*const C_stream",
            Self::TensorArray => "*mut *mut CTensor",
            Self::TensorListOut => "*mut *mut *mut CTensor",
            Self::I64Out => "*mut i64",
            Self::ConstBytes | Self::StringData => "*const u8",
            Self::I64Data => "*const i64",
            Self::F64Data => "*const f64",
            Self::TensorData => "*const *mut CTensor",
            Self::ScalarData => "*const *mut C_scalar",
        }
    }
}

struct Slot {
    name: String,
    ty: AbiType,
    suffix: Suffix,
}

#[derive(Clone, Copy)]
enum Suffix {
    None,
    RustUnderscore,
    Field(&'static str),
}

impl Slot {
    fn new(name: &str, ty: AbiType, suffix: Suffix) -> Self {
        Self { name: name.to_owned(), ty, suffix }
    }

    fn cpp(&self, out: &mut String, named: bool) {
        let ty = self.ty.cpp();
        out.push_str(ty);
        if named {
            if !ty.ends_with(" *") && !ty.ends_with(" **") {
                out.push(' ');
            }
            out.push_str(&self.name);
            if let Suffix::Field(field) = self.suffix {
                out.push_str(field);
            }
        }
    }

    fn rust(&self, out: &mut String) {
        out.push_str(&self.name);
        match self.suffix {
            Suffix::None => {}
            Suffix::RustUnderscore => out.push('_'),
            Suffix::Field(field) => out.push_str(field),
        }
        write!(out, ": {}", self.ty.rust()).unwrap();
    }
}

impl BindingType {
    fn slots(self, name: &str, slots: &mut Vec<Slot>) {
        use AbiType as A;
        use BindingType::*;
        use Suffix::{Field, RustUnderscore};

        let layout: &[(AbiType, Suffix)] = match self {
            Bool | BoolOption | Device | DeviceOption | ScalarType | ScalarTypeOption => {
                &[(A::CInt, RustUnderscore)]
            }
            DeviceIndex | Layout | LayoutOption | MemoryFormat | RequiredMemoryFormat => {
                &[(A::I8, RustUnderscore)]
            }
            Storage => &[(A::Storage, RustUnderscore)],
            Generator => &[(A::Generator, RustUnderscore)],
            Stream => &[(A::Stream, RustUnderscore)],
            BoolArray(_) => &[(A::ConstBytes, RustUnderscore)],
            Int64 => &[(A::I64, RustUnderscore)],
            Double => &[(A::F64, RustUnderscore)],
            Tensor | TensorOption => &[(A::Tensor, RustUnderscore)],
            Scalar | ScalarOption => &[(A::Scalar, RustUnderscore)],
            Str => &[(A::StringData, Field("_ptr")), (A::CInt, Field("_len"))],
            IntList | IntListOption => &[(A::I64Data, Field("_data")), (A::CInt, Field("_len"))],
            DoubleList => &[(A::F64Data, Field("_data")), (A::CInt, Field("_len"))],
            TensorList | TensorOptList => {
                &[(A::TensorData, Field("_data")), (A::CInt, Field("_len"))]
            }
            ScalarList => &[(A::ScalarData, Field("_data")), (A::CInt, Field("_len"))],
            Int64Option => &[(A::I64, Field("_v")), (A::Byte, Field("_null"))],
            DoubleOption => &[(A::F64, Field("_v")), (A::Byte, Field("_null"))],
            TensorOptions => &[(A::CInt, Field("_kind")), (A::CInt, Field("_device"))],
        };
        slots.extend(layout.iter().map(|&(ty, suffix)| Slot::new(name, ty, suffix)));
    }
}

/// Validate that both adapter directions consume the declared input slots.
pub(crate) fn verify_call(function: &Function) -> Result<(), String> {
    use crate::model::CallTarget;
    if matches!(function.call, CallTarget::TensorMethod)
        && !function.args().next().is_some_and(|arg| arg.ty == BindingType::Tensor)
    {
        return Err("C++ method requires a leading tensor handle".into());
    }

    let mut cpp_names = std::collections::BTreeSet::new();
    for arg in function.args() {
        let mut slots = Vec::new();
        arg.ty.slots(&arg.name, &mut slots);
        let encoded = arg.binding_slots(false);
        let suffix = |slot: &Slot| match slot.suffix {
            Suffix::Field(field) => field,
            Suffix::None | Suffix::RustUnderscore => "",
        };
        if !slots.iter().map(suffix).eq(encoded.iter().map(|(field, _)| *field)) {
            return Err(format!("Rust encoder slot mismatch for {}", arg.name));
        }

        let expression = arg.cpp_arg();
        let tokens = expression.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        let tokens: std::collections::BTreeSet<_> = tokens.collect();
        for slot in &slots {
            let name = format!("{}{}", slot.name, suffix(slot));
            if !tokens.contains(name.as_str()) {
                return Err(format!("C++ decoder does not consume slot {name}"));
            }
            if !cpp_names.insert(name.clone()) {
                return Err(format!("duplicate C++ argument slot {name}"));
            }
        }
    }
    Ok(())
}

pub(crate) struct Signature {
    slots: Vec<Slot>,
    anonymous_output: bool,
    result: AbiType,
}

impl Signature {
    pub(crate) fn lower(function: &Function) -> Self {
        use AbiType as A;
        let mut slots = Vec::new();
        let result = match &function.returns.transport {
            ReturnTransport::Void => A::Void,
            ReturnTransport::OwnedTensorArray(_) => {
                slots.push(Slot::new("out__", A::TensorArray, Suffix::None));
                A::Void
            }
            ReturnTransport::OwnedTensorList => A::TensorArray,
            ReturnTransport::OwnedScalar => A::Scalar,
            ReturnTransport::Tuple(fields) => {
                slots.extend(fields.iter().enumerate().map(|(i, field)| {
                    let ty = match field {
                        ReturnItem::OwnedTensor => A::TensorArray,
                        ReturnItem::OwnedTensorList => A::TensorListOut,
                        ReturnItem::Int64 => A::I64Out,
                    };
                    Slot::new(&format!("out_{i}"), ty, Suffix::None)
                }));
                A::Void
            }
            ReturnTransport::Direct(scalar) => match scalar {
                ScalarReturn::Bool | ScalarReturn::Kind | ScalarReturn::QScheme => A::CInt,
                ScalarReturn::Int64 => A::I64,
                ScalarReturn::Double => A::F64,
            },
        };
        for arg in function.args() {
            arg.ty.slots(&arg.name, &mut slots);
        }
        Self {
            slots,
            anonymous_output: matches!(
                function.returns.transport,
                ReturnTransport::OwnedTensorArray(_)
            ),
            result,
        }
    }

    pub(crate) fn cpp(&self, name: &str, definition: bool) -> String {
        let mut out = format!(
            "{}{}atg_{name}(",
            self.result.cpp(),
            if matches!(self.result, AbiType::TensorArray) { "" } else { " " }
        );
        self.parameters(&mut out, |out, index, slot| {
            let named = definition || index != 0 || !self.anonymous_output;
            slot.cpp(out, named);
        });
        out.push(')');
        out
    }

    pub(crate) fn rust(&self, name: &str) -> String {
        let mut out = format!("    pub fn atg_{name}(");
        self.parameters(&mut out, |out, _, slot| slot.rust(out));
        out.push(')');
        if !matches!(self.result, AbiType::Void) {
            write!(out, " -> {}", self.result.rust()).unwrap();
        }
        out
    }

    fn parameters(&self, out: &mut String, render: impl Fn(&mut String, usize, &Slot)) {
        for (index, slot) in self.slots.iter().enumerate() {
            if index > 0 {
                out.push_str(", ");
            }
            render(out, index, slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Signature;
    use crate::model::{Arg, BindingType, CallTarget, Function, ReturnItem, ReturnTransport};
    use crate::schema::Access;

    #[test]
    fn lowers_tuple_outputs_before_expanded_inputs() {
        let function = Function {
            name: "example".into(),
            arguments: [
                ("shape", BindingType::IntList),
                ("scale", BindingType::DoubleOption),
                ("options", BindingType::TensorOptions),
            ]
            .into_iter()
            .map(|(name, ty)| Arg { name: name.into(), ty, access: Access::Unknown }.into())
            .collect(),
            returns: ReturnTransport::Tuple(vec![ReturnItem::OwnedTensorList, ReturnItem::Int64])
                .into(),
            call: CallTarget::TorchNamespace,
            prefixed: false,
        };
        let signature = Signature::lower(&function);
        assert_eq!(
            signature.cpp("example", false),
            "void atg_example(tensor **out_0, int64_t *out_1, int64_t *shape_data, int shape_len, double scale_v, uint8_t scale_null, int options_kind, int options_device)"
        );
        assert_eq!(
            signature.rust("example"),
            "    pub fn atg_example(out_0: *mut *mut *mut CTensor, out_1: *mut i64, shape_data: *const i64, shape_len: c_int, scale_v: f64, scale_null: i8, options_kind: c_int, options_device: c_int)"
        );
    }

    #[test]
    fn renders_fixed_output_without_input_slots() {
        let function = Function {
            name: "factory".into(),
            arguments: vec![],
            returns: ReturnTransport::OwnedTensorArray(1).into(),
            call: CallTarget::TorchNamespace,
            prefixed: false,
        };
        let signature = Signature::lower(&function);
        assert_eq!(signature.cpp("factory", false), "void atg_factory(tensor *)");
        assert_eq!(signature.cpp("factory", true), "void atg_factory(tensor *out__)");
        assert_eq!(signature.rust("factory"), "    pub fn atg_factory(out__: *mut *mut CTensor)");
    }
}
