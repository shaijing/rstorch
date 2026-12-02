//! Ordered rewrite rules for the binding IR.

use crate::model::{Function, RustReturn};
use crate::schema::{self, Declaration};

/// An operator variant and its editable Rust binding.
pub struct Binding<'a> {
    pub(crate) operator: &'a str,
    pub(crate) overload: &'a str,
    pub(crate) variant: Option<&'a str>,
    pub(crate) function: &'a mut Function,
}

impl Binding<'_> {
    /// Dispatcher operator name without a namespace.
    pub fn operator(&self) -> &str {
        self.operator
    }

    /// Dispatcher overload name. An empty string identifies the base overload.
    pub fn overload(&self) -> &str {
        self.overload
    }

    /// An additional exported variant such as `alpha` or `generator`.
    pub fn variant(&self) -> Option<&str> {
        self.variant
    }

    /// Expose an i64 ABI result as a checked Rust usize.
    pub fn return_checked_usize(&mut self) {
        self.function.returns.rust = RustReturn::CheckedUsize;
    }

    /// Set the documentation on the generated Rust methods.
    pub fn set_rust_doc(&mut self, doc: impl Into<String>) {
        self.function.rust_doc = Some(doc.into());
    }
}

/// A rewrite applied after generic lowering and before code generation.
pub trait Rule {
    fn name(&self) -> &'static str;

    fn matches(&self, _binding: &Binding<'_>) -> bool {
        true
    }

    fn run(&self, binding: &mut Binding<'_>) -> Result<(), String>;
}

/// The default rules followed by any caller-supplied rules in registration order.
pub struct RulePipeline {
    rules: Vec<Box<dyn Rule>>,
}

impl Default for RulePipeline {
    fn default() -> Self {
        Self { rules: vec![Box::new(Numel)] }
    }
}

impl RulePipeline {
    pub fn add(&mut self, rule: impl Rule + 'static) {
        self.rules.push(Box::new(rule));
    }

    pub(crate) fn run(&self, mut binding: Binding<'_>) -> Result<(), String> {
        for rule in &self.rules {
            if rule.matches(&binding) {
                rule.run(&mut binding).and_then(|()| verify(binding.function)).map_err(
                    |error| {
                        format!(
                            "aten::{} (overload {:?}, variant {:?}): rule {}: {error}",
                            binding.operator,
                            binding.overload,
                            binding.variant,
                            rule.name()
                        )
                    },
                )?;
            }
        }
        Ok(())
    }
}

pub(crate) fn verify(function: &Function) -> Result<(), String> {
    crate::abi::verify_call(function)?;
    function.returns.verify(&function.arguments).map_err(str::to_owned)
}

struct Numel;

impl Rule for Numel {
    fn name(&self) -> &'static str {
        "numel-usize"
    }

    fn matches(&self, binding: &Binding<'_>) -> bool {
        binding.operator() == "numel" && binding.overload().is_empty()
    }

    fn run(&self, binding: &mut Binding<'_>) -> Result<(), String> {
        binding.return_checked_usize();
        binding.set_rust_doc("Returns the total number of elements in the tensor.");
        Ok(())
    }
}

pub(crate) fn add_fallbacks(
    declarations: &mut Vec<Declaration>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !declarations
        .iter()
        .any(|decl| decl.operator_name == "numel" && decl.overload_name.is_empty())
    {
        declarations.extend(schema::parse(NUMEL_FALLBACK)?);
    }
    Ok(())
}

// PyTorch 2.11 omits aten::numel from Declarations.yaml. TensorBase still
// exposes the same C++ member, so supply the input consumed by the normal rule.
const NUMEL_FALLBACK: &str = r#"
- name: numel
  operator_name: numel
  overload_name: ""
  deprecated: false
  method_of: [Tensor]
  schema_string: aten::numel(Tensor self) -> int
  arguments:
  - {name: self, dynamic_type: "at::Tensor", type: "const at::Tensor &"}
  returns:
  - {dynamic_type: "int64_t", type: "int64_t"}
"#;

#[cfg(test)]
mod tests {
    use super::{Binding, Rule, RulePipeline};
    use crate::plan::functions_with_rules;

    struct DocumentNumel(&'static str);

    impl Rule for DocumentNumel {
        fn name(&self) -> &'static str {
            "document-numel"
        }

        fn matches(&self, binding: &Binding<'_>) -> bool {
            binding.operator() == "numel" && binding.overload().is_empty()
        }

        fn run(&self, binding: &mut Binding<'_>) -> Result<(), String> {
            binding.set_rust_doc(self.0);
            Ok(())
        }
    }

    #[test]
    fn caller_rules_run_in_registration_order() {
        let mut pipeline = RulePipeline::default();
        pipeline.add(DocumentNumel("First doc"));
        pipeline.add(DocumentNumel("Second doc"));
        let bindings = functions_with_rules("[]", &pipeline, None).unwrap();
        assert_eq!(bindings["numel"].rust_doc.as_deref(), Some("Second doc"));
        assert_eq!(bindings["grad"].rust_doc, None);
    }

    struct InvalidReturn;

    impl Rule for InvalidReturn {
        fn name(&self) -> &'static str {
            "invalid-return"
        }

        fn run(&self, binding: &mut Binding<'_>) -> Result<(), String> {
            binding.return_checked_usize();
            Ok(())
        }
    }

    #[test]
    fn reports_the_rule_that_made_the_ir_invalid() {
        let mut pipeline = RulePipeline::default();
        pipeline.add(InvalidReturn);
        let error = functions_with_rules("[]", &pipeline, None).err().unwrap().to_string();
        assert!(error.contains(
            "rule invalid-return: checked usize return requires a signed 64-bit ABI value"
        ));
    }
}
