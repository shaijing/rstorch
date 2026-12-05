use crate::codegen::abi::{Decode, SlotRole};
use crate::codegen::model::{Arg, BindingType::*, CallTarget, Function};
use crate::codegen::schema::Access;
use std::borrow::Cow;

pub(crate) fn rust_name(name: &str) -> String {
    let mapped = match name {
        "t" => "tr",
        "where" => "where_",
        "view" => "view_",
        "unsafe" => "unsafe_",
        "to_device" => "to_device_",
        _ => name,
    };
    let name = mapped.to_ascii_lowercase().replace("__", "_");
    if name.starts_with('_') { format!("internal{name}") } else { name }
}

impl Arg {
    pub(crate) fn cpp_arg(&self) -> String {
        let n = &self.name;
        let operands = Decode::for_type(self.ty).operands(n);
        let pair = || {
            let [first, second] = operands.as_slice() else { unreachable!("two ABI operands") };
            (first, second)
        };
        match self.ty {
            Scalar | Tensor => format!("*{n}"),
            ScalarOption => format!("({n} ? std::optional<at::Scalar>(*{n}) : std::nullopt)"),
            Layout => format!("static_cast<at::Layout>({n})"),
            LayoutOption => format!(
                "({n} == -1 ? c10::nullopt : c10::optional<at::Layout>(static_cast<at::Layout>({n})))"
            ),
            TensorOption => format!("({n} ? ::std::optional<at::Tensor>(*{n}) : ::std::nullopt)"),
            Bool => format!("(bool){n}"),
            BoolOption => format!("({n} < 0 ? std::nullopt : std::optional<bool>({n} != 0))"),
            DeviceOption => format!(
                "({n} == INT32_MIN ? std::nullopt : std::optional<at::Device>(device_of_int({n})))"
            ),
            DeviceIndex => format!("static_cast<at::DeviceIndex>({n})"),
            Storage => format!("*{n}"),
            BoolArray(len) => {
                let entries =
                    (0..len).map(|i| format!("{n}[{i}] != 0")).collect::<Vec<_>>().join(", ");
                format!("std::array<bool, {len}>{{{entries}}}")
            }
            MemoryFormat => format!(
                "({n} < 0 ? std::nullopt : std::optional<at::MemoryFormat>(static_cast<at::MemoryFormat>({n})))"
            ),
            RequiredMemoryFormat => format!("static_cast<at::MemoryFormat>({n})"),
            Generator => format!("({n} ? std::optional<at::Generator>(*{n}) : std::nullopt)"),
            Stream => format!("*{n}"),
            IntList => {
                let (data, len) = pair();
                format!("torch::IntArrayRef({data}, {len})")
            }
            IntListOption => {
                let (data, len) = pair();
                format!(
                    "{data} == nullptr ? c10::nullopt : c10::optional<torch::IntArrayRef>(torch::IntArrayRef({data}, {len}))"
                )
            }
            DoubleList => {
                let (data, len) = pair();
                format!("at::ArrayRef<double>({data}, {len})")
            }
            Str => {
                let (ptr, len) = pair();
                format!("std::string({ptr}, {len})")
            }
            TensorOptList => {
                let (data, len) = pair();
                format!("of_carray_tensor_opt({data}, {len})")
            }
            ScalarList => {
                let (data, len) = pair();
                format!("of_carray_scalar({data}, {len})")
            }
            TensorList => {
                let (data, len) = pair();
                format!("of_carray_tensor({data}, {len})")
            }
            TensorOptions => {
                let (device, kind) = pair();
                format!("at::device(device_of_int({device})).dtype(at::ScalarType({kind}))")
            }
            Int64Option => {
                let (null, value) = pair();
                format!("{null} ? c10::nullopt : c10::optional<int64_t>({value})")
            }
            DoubleOption => {
                let (null, value) = pair();
                format!("{null} ? c10::nullopt : c10::optional<double>({value})")
            }
            ScalarType => format!("at::ScalarType({n})"),
            ScalarTypeOption => format!(
                "{n} < 0 ? c10::nullopt : c10::optional<at::ScalarType>(at::ScalarType({n}))"
            ),
            Device => format!("device_of_int({n})"),
            Int64 | Double => n.clone(),
        }
    }

    fn rust_decl(&self) -> String {
        let ty = match self.ty {
            Bool => "bool",
            BoolOption => "Option<bool>",
            DeviceOption => "Option<Device>",
            DeviceIndex => "i8",
            Storage => "&crate::Storage",
            BoolArray(len) => return format!("{}: [bool; {len}]", rust_name(&self.name)),
            MemoryFormat => "Option<crate::MemoryFormat>",
            RequiredMemoryFormat => "crate::MemoryFormat",
            Generator => "Option<&crate::Generator>",
            Stream => "&crate::CudaStream",
            Int64 if self.name == "reduction" => "crate::Reduction",
            Int64 => "i64",
            Double => "f64",
            Tensor if self.access == Access::Write => "&mut Tensor",
            Tensor => "&Tensor",
            TensorOption if self.access == Access::Write => "Option<M>",
            TensorOption => "Option<T>",
            IntList => "impl IntList",
            IntListOption => "impl IntListOption",
            DoubleList => "impl DoubleList",
            TensorOptList if self.access == Access::Write => "&mut [Option<M>]",
            TensorOptList => "&[Option<T>]",
            TensorList if self.access == Access::Write => "&mut [M]",
            TensorList => "&[T]",
            Str => "&str",
            TensorOptions => "(Kind, Device)",
            Int64Option => "impl Into<Option<i64>>",
            DoubleOption => "impl Into<Option<f64>>",
            Scalar => "S",
            ScalarOption => "Option<&Scalar>",
            ScalarList => "&[Scalar]",
            ScalarType => "Kind",
            ScalarTypeOption => "impl Into<Option<Kind>>",
            Device => "Device",
            Layout => "Layout",
            LayoutOption => "Option<Layout>",
        };
        format!("{}: {ty}", rust_name(&self.name))
    }

    pub(crate) fn binding_slots(&self, receiver: bool) -> Vec<(SlotRole, String)> {
        let n = if receiver { Cow::Borrowed("self") } else { Cow::Owned(rust_name(&self.name)) };
        let value = match self.ty {
            Tensor => format!("{n}.c_tensor"),
            Scalar => format!("{n}.into().c_scalar"),
            ScalarOption => format!("{n}.map_or(std::ptr::null_mut(), |value| value.c_scalar)"),
            ScalarList => {
                return vec![
                    (
                        SlotRole::Data,
                        format!("{n}.iter().map(|s| s.c_scalar).collect::<Vec<_>>().as_ptr()"),
                    ),
                    (SlotRole::Length, format!("{n}.len() as i32")),
                ];
            }
            Bool => format!("if {n} {{ 1 }} else {{ 0 }}"),
            BoolOption => format!("{n}.map_or(-1, i32::from)"),
            DeviceOption => format!("{n}.map_or(i32::MIN, Device::c_int)"),
            DeviceIndex => n.into_owned(),
            Storage => format!("{n}.handle.as_ptr()"),
            BoolArray(_) => format!("{n}.map(u8::from).as_ptr()"),
            MemoryFormat => format!("{n}.map_or(-1, |format| format as i8)"),
            RequiredMemoryFormat => format!("{n} as i8"),
            Generator => {
                format!("{n}.map_or(std::ptr::null_mut(), |generator| generator.handle.as_ptr())")
            }
            Stream => format!("{n}.handle.as_ptr()"),
            ScalarType | Device => format!("{n}.c_int()"),
            ScalarTypeOption => format!("{n}.into().map_or(-1, |s| s.c_int())"),
            TensorOptions => {
                return vec![
                    (SlotRole::Kind, format!("{n}.0.c_int()")),
                    (SlotRole::Device, format!("{n}.1.c_int()")),
                ];
            }
            Int64Option => {
                return vec![
                    (SlotRole::ScalarValue, format!("{n}.unwrap_or(0i64)")),
                    (SlotRole::IsNull, format!("{n}.is_none() as i8")),
                ];
            }
            DoubleOption => {
                return vec![
                    (SlotRole::ScalarValue, format!("{n}.unwrap_or(f64::NAN)")),
                    (SlotRole::IsNull, format!("{n}.is_none() as i8")),
                ];
            }
            Str => {
                return vec![
                    (SlotRole::StringPointer, format!("{n}.as_ptr()")),
                    (SlotRole::Length, format!("{n}.len() as i32")),
                ];
            }
            IntList | IntListOption | DoubleList => {
                return vec![
                    (SlotRole::Data, format!("{n}.as_ptr()")),
                    (SlotRole::Length, format!("{n}.len_i32()")),
                ];
            }
            TensorOptList => {
                return vec![
                    (SlotRole::Data, format!("ptr_list_opt({n}).as_ptr()")),
                    (SlotRole::Length, format!("{n}.len() as i32")),
                ];
            }
            TensorList => {
                return vec![
                    (SlotRole::Data, format!("ptr_list({n}).as_ptr()")),
                    (SlotRole::Length, format!("{n}.len() as i32")),
                ];
            }
            TensorOption => {
                format!("{n}.as_ref().map_or(std::ptr::null_mut(), |t| t.borrow().c_tensor)")
            }
            Int64 if n == "reduction" => "reduction.to_int()".into(),
            Layout => format!("{n}.to_i8()"),
            LayoutOption => format!("{n}.map_or(-1, |s| s.to_i8())"),
            Int64 | Double => n.into_owned(),
        };
        vec![(SlotRole::Value, value)]
    }
}

impl CallTarget {
    fn qualified_scope(&self) -> &'static str {
        match self {
            Self::TensorMethod => "at::Tensor::",
            Self::AtNamespace => "at::",
            Self::TorchNamespace => "torch::",
        }
    }
}

impl Function {
    pub(crate) fn cpp_overload(&self) -> String {
        use crate::codegen::model::ArgumentPassing;
        let scope = self.call.qualified_scope();
        let skip = usize::from(matches!(self.call, CallTarget::TensorMethod));
        let params = self
            .arguments
            .iter()
            .skip(skip)
            .map(|argument| {
                let suffix = match argument.passing {
                    ArgumentPassing::Explicit(_) => "",
                    ArgumentPassing::CppDefault | ArgumentPassing::UnsupportedCppDefault => {
                        " [default]"
                    }
                };
                format!("{}{suffix}", argument.cpp_type)
            })
            .collect::<Vec<_>>()
            .join(", ");
        format!("{scope}{}({params})", self.name)
    }

    pub(crate) fn cpp_overload_probe(&self, symbol: &str) -> Option<String> {
        let probe = self.overload_probe.as_ref()?;
        let params =
            self.arguments.iter().map(|arg| arg.cpp_type.as_str()).collect::<Vec<_>>().join(", ");
        // Default arguments are part of the declared function signature. The shim
        // keeps its normal call expression so C++ applies any omitted defaults.
        let scope = self.call.qualified_scope();
        Some(format!(
            "using check_atg_{symbol} = decltype(static_cast<{} (*)({params})>(&{scope}{}));",
            probe.result, self.name,
        ))
    }

    pub fn cpp_call(&self) -> String {
        let mut args = self.args();
        let scope = match self.call {
            CallTarget::TensorMethod => {
                let head = args.next().expect("C++ method receiver");
                format!("{}->", head.name)
            }
            CallTarget::AtNamespace => "at::".into(),
            CallTarget::TorchNamespace => "torch::".into(),
        };
        let args = args.map(Arg::cpp_arg).collect::<Vec<_>>().join(", ");
        format!("{scope}{}({args})", self.name)
    }

    pub fn generics(&self) -> String {
        let mut bounds = Vec::new();
        let tensor_args = || {
            self.args().filter(|arg| matches!(arg.ty, TensorOption | TensorList | TensorOptList))
        };
        if tensor_args().any(|arg| arg.access != Access::Write) {
            bounds.push("T: Borrow<Tensor>");
        }
        if tensor_args().any(|arg| arg.access == Access::Write) {
            bounds.push("M: std::borrow::BorrowMut<Tensor>");
        }
        if self.args().any(|arg| arg.ty == Scalar) {
            bounds.push("S: Into<Scalar>");
        }
        if bounds.is_empty() { String::new() } else { format!("<{}>", bounds.join(", ")) }
    }

    pub fn receiver(&self) -> Option<usize> {
        ["self", "input"].into_iter().find_map(|name| {
            let mut matches =
                self.args().enumerate().filter(|(_, a)| a.ty == Tensor && a.name == name);
            let (index, _) = matches.next()?;
            matches.next().is_none().then_some(index)
        })
    }

    pub fn rust_decl(&self, receiver: Option<usize>) -> String {
        let mut args = Vec::new();
        if let Some(index) = receiver {
            let access = self.args().nth(index).expect("valid Rust receiver").access;
            let writable = match access {
                Access::Write => true,
                Access::Read => false,
                Access::Unknown => self.name.ends_with('_') || self.name == "set_data",
            };
            let arg = if writable { "&mut self" } else { "&self" };
            args.push(arg.into());
        }
        args.extend(
            self.args()
                .enumerate()
                .filter(|(i, _)| Some(*i) != receiver)
                .map(|(_, a)| a.rust_decl()),
        );
        args.join(", ")
    }

    pub fn binding_args(&self, receiver: Option<usize>) -> String {
        self.args()
            .enumerate()
            .map(|(i, a)| {
                a.binding_slots(Some(i) == receiver)
                    .into_iter()
                    .map(|(_, value)| value)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .collect::<Vec<_>>()
            .join(",\n                ")
    }
}

#[cfg(test)]
mod tests {
    use crate::codegen::plan::functions;

    #[test]
    fn derives_rust_borrows_from_schema_effects() {
        let declarations = r#"
- name: update
  operator_name: update
  overload_name: ""
  deprecated: false
  method_of: [namespace]
  schema_string: aten::update(Tensor(a!) self, Tensor(b!)? output, Tensor(c!)[] buffers, Tensor(d!)?[] optional_buffers, Tensor(e)[] input) -> Tensor(a!)
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  - {name: output, dynamic_type: "at::Tensor", is_nullable: true}
  - {name: buffers, dynamic_type: "at::TensorList"}
  - {name: optional_buffers, dynamic_type: "const c10::List<::std::optional<at::Tensor>> &"}
  - {name: input, dynamic_type: "at::TensorList"}
  returns:
  - {dynamic_type: "at::Tensor"}
- name: view
  operator_name: view
  overload_name: ""
  deprecated: false
  method_of: [Tensor]
  schema_string: aten::view(Tensor(a -> *) self) -> Tensor(a)
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  returns:
  - {dynamic_type: "at::Tensor"}
- name: legacy_
  operator_name: legacy_
  overload_name: ""
  deprecated: false
  method_of: [Tensor]
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  returns: []
"#;
        let bindings = functions(declarations).unwrap();
        let update = &bindings["update"];
        assert_eq!(
            update.rust_decl(update.receiver()),
            "&mut self, output: Option<M>, buffers: &mut [M], optional_buffers: &mut [Option<M>], input: &[T]"
        );
        assert_eq!(update.generics(), "<T: Borrow<Tensor>, M: std::borrow::BorrowMut<Tensor>>");
        assert_eq!(bindings["view"].rust_decl(Some(0)), "&self");
        assert_eq!(bindings["legacy_"].rust_decl(Some(0)), "&mut self");
    }
}
