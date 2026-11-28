use crate::model::{Arg, Function, Type::*};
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
    if name.starts_with('_') {
        format!("internal{name}")
    } else {
        name
    }
}

impl Arg {
    pub fn cpp_decl(&self) -> String {
        let n = &self.name;
        let ty = match self.ty {
            IntList | IntListOption => "int64_t",
            DoubleList => "double",
            TensorOptList | TensorList => "tensor",
            ScalarList => "const scalar",
            Bool | Device | ScalarType | ScalarTypeOption => return format!("int {n}"),
            DeviceIndex => return format!("int8_t {n}"),
            DeviceOption | BoolOption => return format!("int {n}"),
            Storage => return format!("storage {n}"),
            MemoryFormat | RequiredMemoryFormat => return format!("int8_t {n}"),
            BoolArray(_) => return format!("const uint8_t *{n}"),
            Generator => return format!("generator {n}"),
            Stream => return format!("torch_stream {n}"),
            Int64 => return format!("int64_t {n}"),
            Double => return format!("double {n}"),
            Tensor | TensorOption => return format!("tensor {n}"),
            Scalar | ScalarOption => return format!("scalar {n}"),
            Layout | LayoutOption => return format!("int8_t {n}"),
            TensorOptions => return format!("int {n}_kind, int {n}_device"),
            Str => return format!("char* {n}_ptr, int {n}_len"),
            Int64Option => return format!("int64_t {n}_v, uint8_t {n}_null"),
            DoubleOption => return format!("double {n}_v, uint8_t {n}_null"),
        };
        format!("{ty} *{n}_data, int {n}_len")
    }

    fn cpp_arg(&self) -> String {
        let n = &self.name;
        match self.ty {
            Scalar | Tensor => format!("*{n}"),
            ScalarOption => format!("({n} ? std::optional<at::Scalar>(*{n}) : std::nullopt)"),
            Layout => format!("static_cast<at::Layout>({n})"),
            LayoutOption => format!("({n} == -1 ? c10::nullopt : c10::optional<at::Layout>(static_cast<at::Layout>({n})))"),
            TensorOption => format!("({n} ? ::std::optional<at::Tensor>(*{n}) : ::std::nullopt)"),
            Bool => format!("(bool){n}"),
            BoolOption => format!("({n} < 0 ? std::nullopt : std::optional<bool>({n} != 0))"),
            DeviceOption => format!("({n} == INT32_MIN ? std::nullopt : std::optional<at::Device>(device_of_int({n})))"),
            DeviceIndex => format!("static_cast<at::DeviceIndex>({n})"),
            Storage => format!("*{n}"),
            BoolArray(len) => {
                let entries = (0..len).map(|i| format!("{n}[{i}] != 0")).collect::<Vec<_>>().join(", ");
                format!("std::array<bool, {len}>{{{entries}}}")
            }
            MemoryFormat => format!("({n} < 0 ? std::nullopt : std::optional<at::MemoryFormat>(static_cast<at::MemoryFormat>({n})))"),
            RequiredMemoryFormat => format!("static_cast<at::MemoryFormat>({n})"),
            Generator => format!("({n} ? std::optional<at::Generator>(*{n}) : std::nullopt)"),
            Stream => format!("*{n}"),
            IntList => format!("torch::IntArrayRef({n}_data, {n}_len)"),
            IntListOption => format!("{n}_data == nullptr ? c10::nullopt : c10::optional<torch::IntArrayRef>(torch::IntArrayRef({n}_data, {n}_len))"),
            DoubleList => format!("at::ArrayRef<double>({n}_data, {n}_len)"),
            Str => format!("std::string({n}_ptr, {n}_len)"),
            TensorOptList => format!("of_carray_tensor_opt({n}_data, {n}_len)"),
            ScalarList => format!("of_carray_scalar({n}_data, {n}_len)"),
            TensorList => format!("of_carray_tensor({n}_data, {n}_len)"),
            TensorOptions => format!("at::device(device_of_int({n}_device)).dtype(at::ScalarType({n}_kind))"),
            Int64Option => format!("{n}_null ? c10::nullopt : c10::optional<int64_t>({n}_v)"),
            DoubleOption => format!("{n}_null ? c10::nullopt : c10::optional<double>({n}_v)"),
            ScalarType => format!("at::ScalarType({n})"),
            ScalarTypeOption => format!("{n} < 0 ? c10::nullopt : c10::optional<at::ScalarType>(at::ScalarType({n}))"),
            Device => format!("device_of_int({n})"),
            Int64 | Double => n.clone(),
        }
    }

    pub fn ffi_decl(&self) -> String {
        let n = &self.name;
        let ty = match self.ty {
            Bool | BoolOption | Device | DeviceOption | ScalarType | ScalarTypeOption => "c_int",
            DeviceIndex => "i8",
            Storage => "*const C_storage",
            Layout | LayoutOption | MemoryFormat | RequiredMemoryFormat => "i8",
            BoolArray(_) => "*const u8",
            Generator => "*mut C_generator",
            Stream => "*const C_stream",
            Int64 => "i64",
            Double => "f64",
            Tensor | TensorOption => "*mut CTensor",
            Scalar | ScalarOption => "*mut C_scalar",
            Str => return format!("{n}_ptr: *const u8, {n}_len: c_int"),
            IntList | IntListOption => return format!("{n}_data: *const i64, {n}_len: c_int"),
            DoubleList => return format!("{n}_data: *const f64, {n}_len: c_int"),
            TensorList | TensorOptList => {
                return format!("{n}_data: *const *mut CTensor, {n}_len: c_int")
            }
            ScalarList => return format!("{n}_data: *const *mut C_scalar, {n}_len: c_int"),
            Int64Option => return format!("{n}_v: i64, {n}_null: i8"),
            DoubleOption => return format!("{n}_v: f64, {n}_null: i8"),
            TensorOptions => return format!("{n}_kind: c_int, {n}_device: c_int"),
        };
        format!("{n}_: {ty}")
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
            Tensor => "&Tensor",
            TensorOption => "Option<T>",
            IntList => "impl IntList",
            IntListOption => "impl IntListOption",
            DoubleList => "impl DoubleList",
            TensorOptList => "&[Option<T>]",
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

    pub fn handle_binding_type(&self) -> Option<&'static str> {
        Some(match self.ty {
            Tensor => "&TensorHandle",
            TensorOption => "Option<&TensorHandle>",
            TensorList => "impl IntoIterator<Item = TensorRef<'a>>",
            TensorOptList => "impl IntoIterator<Item = Option<TensorRef<'a>>>",
            Bool => "bool",
            BoolOption => "Option<bool>",
            Int64 => "i64",
            Int64Option => "Option<i64>",
            Double => "f64",
            DoubleOption => "Option<f64>",
            Str => "&str",
            _ => return None,
        })
    }

    pub fn handle_binding_arg(&self, receiver: bool) -> String {
        let n = if receiver { "self".into() } else { rust_name(&self.name) };
        match self.ty {
            Tensor => format!("{n}.handle()"),
            TensorOption => format!("{n}.as_ref().map(|tensor| tensor.borrow().handle())"),
            TensorList => format!("{n}.iter().map(|tensor| tensor.borrow().handle().as_tensor_ref())"),
            TensorOptList => format!("{n}.iter().map(|tensor| tensor.as_ref().map(|tensor| tensor.borrow().handle().as_tensor_ref()))"),
            Int64 if n == "reduction" => "reduction.to_int()".into(),
            _ => n,
        }
    }

    pub fn handle_to_ffi_arg(&self, n: &str) -> String {
        match self.ty {
            Tensor => format!("{n}.as_ptr()"),
            TensorOption => format!("{n}.map_or(std::ptr::null_mut(), TensorHandle::as_ptr)"),
            TensorList | TensorOptList => format!("{n}_data.as_ptr(), {n}_len"),
            Bool => format!("i32::from({n})"),
            BoolOption => format!("{n}.map_or(-1, i32::from)"),
            Int64Option => format!("{n}.unwrap_or(0), u8::from({n}.is_none()) as i8"),
            DoubleOption => format!("{n}.unwrap_or(f64::NAN), u8::from({n}.is_none()) as i8"),
            Str => format!("{n}.as_ptr(), {n}_len"),
            Int64 | Double => n.into(),
            _ => unreachable!("argument without an owned handle binding"),
        }
    }

    fn binding_arg(&self, receiver: bool) -> String {
        let n = if receiver { Cow::Borrowed("self") } else { Cow::Owned(rust_name(&self.name)) };
        match self.ty {
            Tensor => format!("{n}.c_tensor()"),
            Scalar => format!("{n}.into().c_scalar"),
            ScalarOption => format!("{n}.map_or(std::ptr::null_mut(), |value| value.c_scalar)"),
            ScalarList => format!(
                "{n}.iter().map(|s| s.c_scalar).collect::<Vec<_>>().as_ptr(), {n}.len() as i32"
            ),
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
            TensorOptions => format!("{n}.0.c_int(), {n}.1.c_int()"),
            Int64Option => format!("{n}.unwrap_or(0i64), {n}.is_none() as i8"),
            DoubleOption => format!("{n}.unwrap_or(f64::NAN), {n}.is_none() as i8"),
            Str => format!("{n}.as_ptr(), {n}.len() as i32"),
            IntList | IntListOption | DoubleList => format!("{n}.as_ptr(), {n}.len_i32()"),
            TensorOptList => format!("ptr_list_opt({n}).as_ptr(), {n}.len() as i32"),
            TensorList => format!("ptr_list({n}).as_ptr(), {n}.len() as i32"),
            TensorOption => {
                format!("{n}.as_ref().map_or(std::ptr::null_mut(), |t| t.borrow().c_tensor())")
            }
            Int64 if n == "reduction" => "reduction.to_int()".into(),
            Layout => format!("{n}.to_i8()"),
            LayoutOption => format!("{n}.map_or(-1, |s| s.to_i8())"),
            Int64 | Double => n.into_owned(),
        }
    }
}

impl Function {
    pub fn cpp_call(&self) -> String {
        let (scope, args) = if self.method {
            let (head, tail) = self.args.split_first().expect("C++ method receiver");
            (format!("{}->", head.name), tail)
        } else if matches!(self.name.as_str(), "normal" | "normal_out") {
            // The torch factory overload hides the tensor overloads in namespace at.
            ("at::".into(), self.args.as_slice())
        } else {
            ("torch::".into(), self.args.as_slice())
        };
        let args = args.iter().map(Arg::cpp_arg).collect::<Vec<_>>().join(", ");
        format!("{scope}{}({args})", self.name)
    }

    pub fn generics(&self) -> &'static str {
        let tensors =
            self.args.iter().any(|a| matches!(a.ty, TensorOption | TensorList | TensorOptList));
        let scalars = self.args.iter().any(|a| a.ty == Scalar);
        match (tensors, scalars) {
            (true, true) => "<T: Borrow<Tensor>, S: Into<Scalar>>",
            (true, false) => "<T: Borrow<Tensor>>",
            (false, true) => "<S: Into<Scalar>>",
            (false, false) => "",
        }
    }

    pub fn receiver(&self) -> Option<usize> {
        ["self", "input"].into_iter().find_map(|name| {
            let mut matches =
                self.args.iter().enumerate().filter(|(_, a)| a.ty == Tensor && a.name == name);
            let (index, _) = matches.next()?;
            matches.next().is_none().then_some(index)
        })
    }

    pub fn rust_decl(&self, receiver: Option<usize>) -> String {
        let mut args = Vec::new();
        if receiver.is_some() {
            let arg = if self.name.ends_with('_') || self.name == "set_data" {
                "&mut self"
            } else {
                "&self"
            };
            args.push(arg.into());
        }
        args.extend(
            self.args
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i) != receiver)
                .map(|(_, a)| a.rust_decl()),
        );
        args.join(", ")
    }

    pub fn binding_args(&self, receiver: Option<usize>) -> String {
        self.args
            .iter()
            .enumerate()
            .map(|(i, a)| a.binding_arg(Some(i) == receiver))
            .collect::<Vec<_>>()
            .join(",\n                ")
    }
}
