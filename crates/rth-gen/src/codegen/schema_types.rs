//! Compatibility between dispatcher types and torchgen's concrete C++ API.
use super::schema_ast::SchemaType::{self, Base, List, Optional};

const OPTIONAL_TENSORS: &str = "c10::List<::std::optional<at::Tensor>>";

fn unref(ty: &str) -> &str {
    ty.strip_prefix("const ").unwrap_or(ty).trim_end_matches(" &")
}

fn representation(ty: &SchemaType<'_>) -> Result<String, String> {
    Ok(match ty {
        Base("int" | "SymInt") => "int64_t",
        Base("float") => "double",
        Base("bool") => "bool",
        Base("str") => "c10::string_view",
        Base("SymBool") => "c10::SymBool",
        Base(name) => return Ok(format!("at::{name}")),
        List { element, size } => match element.as_ref() {
            Base("int" | "SymInt") => "at::IntArrayRef",
            Base("Tensor") => "at::TensorList",
            Base("Scalar") => "at::ArrayRef<at::Scalar>",
            Base("float") => "at::ArrayRef<double>",
            Base("Dimname") => "at::DimnameList",
            Base("bool") if let Some(n) = size => return Ok(format!("::std::array<bool,{n}>")),
            Optional(inner) if **inner == Base("Tensor") => OPTIONAL_TENSORS,
            _ => return Err(format!("unsupported schema list {ty:?}")),
        },
        Optional(_) => return Err(format!("unsupported nested optional {ty:?}")),
    }
    .to_owned())
}

pub(super) fn check(
    ty: &SchemaType<'_>,
    dynamic: Option<&str>,
    cpp: Option<&str>,
    nullable: Option<bool>,
    size: Option<usize>,
    is_return: bool,
) -> Result<bool, String> {
    let (inner, optional) = match ty {
        Optional(inner) => (inner.as_ref(), true),
        _ => (ty, false),
    };
    let expected = representation(inner)?;
    if is_return && (optional || expected == OPTIONAL_TENSORS) {
        return Err(format!("unsupported optional return {ty:?}"));
    }
    if optional && expected == "at::TensorList" {
        return Err("unsupported optional Tensor[]? container".into());
    }
    // torchgen also marks a list with nullable elements as nullable.
    let expected_nullable = optional || expected == OPTIONAL_TENSORS;
    if let Some(actual) = nullable
        && actual != expected_nullable
    {
        return Err(format!("{ty:?} expects is_nullable={expected_nullable}, got {actual}"));
    }
    if let Some(n) = size
        && !matches!(inner, List {size:Some(m),..} if *m == n)
    {
        return Err(format!("size {n} disagrees with {ty:?}"));
    }
    let compatible = |s: &str| {
        s == expected
            || (expected == OPTIONAL_TENSORS && s == "c10::List<c10::optional<at::Tensor>>")
            || (*inner == Base("SymInt") && s == "c10::SymInt")
            || (!is_return && expected == "at::TensorList" && s == "at::ITensorListRef")
    };
    if let Some(actual) = dynamic
        && !compatible(unref(actual))
    {
        return Err(format!("{ty:?} expects dynamic_type {expected}, got {actual}"));
    }
    if let Some(actual) = cpp {
        let raw = unref(actual);
        let valid = if optional {
            (expected == "at::IntArrayRef" && raw == "at::OptionalIntArrayRef")
                || raw
                    .strip_prefix("::std::optional<")
                    .and_then(|s| s.strip_suffix('>'))
                    .is_some_and(compatible)
        } else if is_return && expected == "at::TensorList" {
            raw == "::std::vector<at::Tensor>"
        } else {
            compatible(raw)
        };
        if !valid {
            return Err(format!(
                "{ty:?} expects {}{expected}, got C++ type {actual}",
                if optional { "optional " } else { "" }
            ));
        }
    }
    Ok(expected_nullable)
}
