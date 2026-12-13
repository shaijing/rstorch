//! The physical signature shared by the C++ shim and Rust FFI.

use crate::codegen::model::{BindingType, Function, ReturnItem, ReturnTransport, ScalarReturn};
use std::fmt::Write as _;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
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

/// Logical operand identity within a single ABI argument.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SlotRole {
    Value,
    Data,
    Length,
    StringPointer,
    ScalarValue,
    IsNull,
    Kind,
    Device,
}

impl SlotRole {
    pub(crate) fn suffix(self) -> &'static str {
        match self {
            Self::Value => "",
            Self::Data => "_data",
            Self::Length => "_len",
            Self::StringPointer => "_ptr",
            Self::ScalarValue => "_v",
            Self::IsNull => "_null",
            Self::Kind => "_kind",
            Self::Device => "_device",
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
    Field(SlotRole),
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
            out.push_str(self.suffix.cpp());
        }
    }

    fn rust(&self, out: &mut String) {
        out.push_str(&self.name);
        out.push_str(self.suffix.rust());
        write!(out, ": {}", self.ty.rust()).unwrap();
    }
}

impl BindingType {
    fn layout(self) -> &'static [(AbiType, Suffix)] {
        use AbiType as A;
        use BindingType::*;
        use Suffix::{Field, RustUnderscore};

        match self {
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
            Str => &[
                (A::StringData, Field(SlotRole::StringPointer)),
                (A::CInt, Field(SlotRole::Length)),
            ],
            IntList | IntListOption => {
                &[(A::I64Data, Field(SlotRole::Data)), (A::CInt, Field(SlotRole::Length))]
            }
            DoubleList => {
                &[(A::F64Data, Field(SlotRole::Data)), (A::CInt, Field(SlotRole::Length))]
            }
            TensorList | TensorOptList => {
                &[(A::TensorData, Field(SlotRole::Data)), (A::CInt, Field(SlotRole::Length))]
            }
            ScalarList => {
                &[(A::ScalarData, Field(SlotRole::Data)), (A::CInt, Field(SlotRole::Length))]
            }
            Int64Option => {
                &[(A::I64, Field(SlotRole::ScalarValue)), (A::Byte, Field(SlotRole::IsNull))]
            }
            DoubleOption => {
                &[(A::F64, Field(SlotRole::ScalarValue)), (A::Byte, Field(SlotRole::IsNull))]
            }
            TensorOptions => {
                &[(A::CInt, Field(SlotRole::Kind)), (A::CInt, Field(SlotRole::Device))]
            }
        }
    }

    fn slots(self, name: &str, slots: &mut Vec<Slot>) {
        slots.extend(self.layout().iter().map(|&(ty, suffix)| Slot::new(name, ty, suffix)));
    }
}

impl Suffix {
    fn cpp(self) -> &'static str {
        self.role().suffix()
    }

    fn rust(self) -> &'static str {
        match self {
            Self::RustUnderscore => "_",
            _ => self.cpp(),
        }
    }

    fn role(self) -> SlotRole {
        match self {
            Self::Field(role) => role,
            Self::None | Self::RustUnderscore => SlotRole::Value,
        }
    }
}

/// C++ decoding operands in semantic order. Options decode device before kind,
/// while the two fields are transmitted kind-first across the ABI.
pub(crate) struct Decode {
    pub roles: &'static [SlotRole],
}

impl Decode {
    pub(crate) fn for_type(ty: BindingType) -> Self {
        use BindingType::*;
        use SlotRole as R;
        let roles: &[SlotRole] = match ty {
            TensorOptions => &[R::Device, R::Kind],
            Int64Option | DoubleOption => &[R::IsNull, R::ScalarValue],
            Str => &[R::StringPointer, R::Length],
            IntList | IntListOption | DoubleList | TensorList | TensorOptList | ScalarList => {
                &[R::Data, R::Length]
            }
            _ => &[R::Value],
        };
        Self { roles }
    }

    fn verify(&self, ty: BindingType, layout: &[(AbiType, Suffix)]) -> Result<(), &'static str> {
        use AbiType as A;
        use SlotRole as R;
        let expected: &[(SlotRole, AbiType)] = match ty {
            BindingType::TensorOptions => &[(R::Device, A::CInt), (R::Kind, A::CInt)],
            BindingType::Int64Option => &[(R::IsNull, A::Byte), (R::ScalarValue, A::I64)],
            BindingType::DoubleOption => &[(R::IsNull, A::Byte), (R::ScalarValue, A::F64)],
            BindingType::Str => &[(R::StringPointer, A::StringData), (R::Length, A::CInt)],
            BindingType::IntList | BindingType::IntListOption => {
                &[(R::Data, A::I64Data), (R::Length, A::CInt)]
            }
            BindingType::DoubleList => &[(R::Data, A::F64Data), (R::Length, A::CInt)],
            BindingType::TensorList | BindingType::TensorOptList => {
                &[(R::Data, A::TensorData), (R::Length, A::CInt)]
            }
            BindingType::ScalarList => &[(R::Data, A::ScalarData), (R::Length, A::CInt)],
            _ => &[(R::Value, ty.layout()[0].0)],
        };
        if !self.roles.iter().copied().eq(expected.iter().map(|&(role, _)| role)) {
            return Err("C++ decoder operand roles are out of order or missing");
        }
        if !expected.iter().all(|&(role, ty_expected)| {
            layout.iter().any(|&(ty, suffix)| suffix.role() == role && ty == ty_expected)
        }) || expected.len() != layout.len()
        {
            return Err("C++ decoder operand types disagree with ABI slots");
        }
        Ok(())
    }

    pub(crate) fn operands(&self, name: &str) -> Vec<String> {
        self.roles.iter().map(|role| format!("{name}{}", role.suffix())).collect()
    }
}

pub(crate) struct Signature {
    slots: Vec<Slot>,
    input_start: usize,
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
        let input_start = slots.len();
        for arg in function.args() {
            arg.ty.slots(&arg.name, &mut slots);
        }
        Self {
            slots,
            input_start,
            anonymous_output: matches!(
                function.returns.transport,
                ReturnTransport::OwnedTensorArray(_)
            ),
            result,
        }
    }

    /// Validate the shared ABI namespace and the adapters for each input.
    pub(crate) fn verify(&self, function: &Function) -> Result<(), String> {
        for (language, suffix) in [("C++", Suffix::cpp as fn(Suffix) -> _), ("Rust", Suffix::rust)]
        {
            let mut names = std::collections::BTreeSet::new();
            for slot in &self.slots {
                let name = format!("{}{}", slot.name, suffix(slot.suffix));
                if !names.insert(name.clone()) {
                    return Err(format!("duplicate {language} ABI slot {name}"));
                }
            }
        }
        let mut inputs = &self.slots[self.input_start..];
        for arg in function.args() {
            let mismatch = || format!("Rust encoder slot mismatch for {}", arg.name);
            let (slots, rest) =
                inputs.split_at_checked(arg.ty.layout().len()).ok_or_else(mismatch)?;
            inputs = rest;
            let encoded = arg.binding_slots(false);
            if !slots
                .iter()
                .map(|slot| (slot.name.as_str(), slot.suffix.role()))
                .eq(encoded.iter().map(|(role, _)| (arg.name.as_str(), *role)))
            {
                return Err(mismatch());
            }
            let layout: Vec<_> = slots.iter().map(|slot| (slot.ty, slot.suffix)).collect();
            Decode::for_type(arg.ty)
                .verify(arg.ty, &layout)
                .map_err(|error| format!("{}: {error}", arg.name))?;
        }
        if !inputs.is_empty() {
            return Err("ABI has unconsumed input slots".into());
        }
        Ok(())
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
    use crate::codegen::model::{
        Arg, BindingType, CallTarget, Function, ReturnItem, ReturnTransport,
    };
    use crate::codegen::schema::Access;

    #[test]
    fn lowers_tuple_outputs_before_expanded_inputs() {
        let function = Function {
            name: "example".into(),
            dispatcher_arity: None,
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
            rust_doc: None,
            overload_probe: None,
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
            dispatcher_arity: None,
            arguments: vec![],
            returns: ReturnTransport::OwnedTensorArray(1).into(),
            call: CallTarget::TorchNamespace,
            prefixed: false,
            rust_doc: None,
            overload_probe: None,
        };
        let signature = Signature::lower(&function);
        assert_eq!(signature.cpp("factory", false), "void atg_factory(tensor *)");
        assert_eq!(signature.cpp("factory", true), "void atg_factory(tensor *out__)");
        assert_eq!(signature.rust("factory"), "    pub fn atg_factory(out__: *mut *mut CTensor)");
    }

    #[test]
    fn rejects_swapped_missing_and_incorrectly_typed_decoder_operands() {
        use super::{AbiType as A, Decode, SlotRole as R, Suffix};

        for (ty, roles) in [
            (BindingType::TensorOptions, &[R::Kind, R::Device][..]),
            (BindingType::TensorList, &[R::Data][..]),
            (BindingType::DoubleOption, &[R::Length, R::ScalarValue][..]),
        ] {
            assert!(Decode { roles }.verify(ty, ty.layout()).is_err());
        }
        let wrong_flag =
            [(A::F64, Suffix::Field(R::ScalarValue)), (A::CInt, Suffix::Field(R::IsNull))];
        assert_eq!(
            Decode::for_type(BindingType::DoubleOption)
                .verify(BindingType::DoubleOption, &wrong_flag),
            Err("C++ decoder operand types disagree with ABI slots")
        );
    }
}
