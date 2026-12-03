//! Ordered rewrite rules for the binding IR.

use super::selection::OperatorSelection;
use crate::codegen::model::{Function, RustReturn};
use crate::codegen::schema::{self, Declaration};

/// An operator variant and its editable Rust binding.
pub struct Binding<'a> {
    pub(crate) operator: &'a str,
    pub(crate) overload: &'a str,
    pub(crate) variant: Option<&'a str>,
    pub(crate) generated_name: &'a mut String,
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

/// A dispatcher overload and the Rust variant being considered for export.
pub struct Candidate<'a> {
    pub operator: &'a str,
    pub overload: &'a str,
    pub variant: Option<&'a str>,
}

/// A selection policy, an IR rewrite, or both.
pub trait Rule {
    fn name(&self) -> &'static str;

    /// Amend the selection policy before generic lowering.
    fn select(&self, _candidate: &Candidate<'_>, selected: bool) -> bool {
        selected
    }

    /// Requires a defaulted schema parameter to be exposed in the bridge signature.
    fn expose_default_argument(&self, _candidate: &Candidate<'_>, _parameter: &str) -> bool {
        false
    }

    fn matches(&self, _binding: &Binding<'_>) -> bool {
        true
    }

    fn run(&self, _binding: &mut Binding<'_>) -> Result<(), String> {
        Ok(())
    }
}

/// The default rules followed by any caller-supplied rules in registration order.
pub struct RulePipeline {
    rules: Vec<Box<dyn Rule>>,
    pub(crate) selection: Option<OperatorSelection>,
}

impl Default for RulePipeline {
    fn default() -> Self {
        Self {
            rules: vec![Box::new(TensorMetadata), Box::new(CopyBindings), Box::new(OutArguments)],
            selection: None,
        }
    }
}

impl RulePipeline {
    /// Retains bindings for the selected dispatcher names. Exported symbols
    /// keep the same names as they have with the full rule pipeline.
    pub fn with_operator_selection(mut self, selection: OperatorSelection) -> Self {
        self.selection = Some(selection);
        self
    }

    pub(crate) fn includes(&self, operator: &str, overload: &str) -> bool {
        self.selection.as_ref().is_none_or(|selection| selection.includes(operator, overload))
    }

    pub fn add(&mut self, rule: impl Rule + 'static) {
        self.rules.push(Box::new(rule));
    }

    pub(crate) fn select(&self, candidate: &Candidate<'_>, selected: bool) -> bool {
        self.rules.iter().fold(selected, |selected, rule| rule.select(candidate, selected))
    }

    pub(crate) fn expose_default_argument(
        &self,
        candidate: &Candidate<'_>,
        parameter: &str,
    ) -> bool {
        self.rules.iter().any(|rule| rule.expose_default_argument(candidate, parameter))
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
    crate::codegen::abi::verify_call(function)?;
    function.returns.verify(&function.arguments).map_err(str::to_owned)
}

struct TensorMetadata;

impl Rule for TensorMetadata {
    fn name(&self) -> &'static str {
        "tensor-metadata"
    }

    fn select(&self, candidate: &Candidate<'_>, selected: bool) -> bool {
        selected
            && match candidate.operator {
                "size" | "stride" => candidate.overload == "int",
                "is_contiguous" if candidate.overload == "memory_format" => {
                    candidate.variant == Some("memory_format")
                }
                _ => true,
            }
    }

    fn matches(&self, binding: &Binding<'_>) -> bool {
        binding.variant().is_none()
            && matches!(
                (binding.operator(), binding.overload()),
                ("numel" | "dim" | "is_contiguous", "") | ("size" | "stride", "int")
            )
    }

    fn run(&self, binding: &mut Binding<'_>) -> Result<(), String> {
        let doc = match binding.operator() {
            "numel" => {
                binding.return_checked_usize();
                "Returns the total number of elements in the tensor."
            }
            "dim" => {
                binding.return_checked_usize();
                "Returns the number of dimensions in the tensor."
            }
            "size" => {
                *binding.generated_name = "size_at".into();
                "Returns the size along the given dimension."
            }
            "stride" => {
                *binding.generated_name = "stride_at".into();
                "Returns the stride along the given dimension."
            }
            _ => "Returns whether the tensor is contiguous in the default memory format.",
        };
        binding.set_rust_doc(doc);
        Ok(())
    }
}

struct CopyBindings;

impl Rule for CopyBindings {
    fn name(&self) -> &'static str {
        "copy-bindings"
    }

    fn select(&self, candidate: &Candidate<'_>, selected: bool) -> bool {
        // The base copy APIs are handwritten. The non-blocking variants keep their own names.
        selected
            && !(matches!(candidate.operator, "copy" | "copy_")
                && candidate.overload.is_empty()
                && candidate.variant.is_none())
    }

    fn matches(&self, binding: &Binding<'_>) -> bool {
        binding.operator() == "clone"
            && binding.overload().is_empty()
            && binding.variant().is_none()
    }

    fn run(&self, binding: &mut Binding<'_>) -> Result<(), String> {
        // The existing clone symbol is assigned to clone.out.
        *binding.generated_name = "clone_tensor".into();
        Ok(())
    }
}

struct OutArguments;

impl Rule for OutArguments {
    fn name(&self) -> &'static str {
        "out-arguments"
    }

    fn select(&self, candidate: &Candidate<'_>, selected: bool) -> bool {
        // The base overload already exposes its optional generator.
        selected
            && (candidate.operator, candidate.overload, candidate.variant)
                != ("bernoulli", "out", Some("generator"))
    }

    fn expose_default_argument(&self, candidate: &Candidate<'_>, parameter: &str) -> bool {
        matches!(
            (candidate.operator, candidate.overload, parameter),
            ("multi_margin_loss", "out", "p" | "margin")
                | ("arange", "start_out", "step")
                | ("bernoulli", "out", "generator")
        )
    }
}

pub(crate) fn add_fallbacks(
    declarations: &mut Vec<Declaration>,
) -> Result<(), Box<dyn std::error::Error>> {
    // PyTorch 2.11 omits these schemas. TensorBase exposes the same C++ members.
    for (name, schema_type, cpp_type) in
        [("numel", "int", "int64_t"), ("dim", "int", "int64_t"), ("is_contiguous", "bool", "bool")]
    {
        if declarations
            .iter()
            .any(|decl| decl.operator_name == name && decl.overload_name.is_empty())
        {
            continue;
        }
        declarations.extend(schema::parse(&format!(
            r#"
- name: {name}
  operator_name: {name}
  overload_name: ""
  deprecated: false
  method_of: [Tensor]
  schema_string: aten::{name}(Tensor self) -> {schema_type}
  arguments:
  - {{name: self, dynamic_type: "at::Tensor", type: "const at::Tensor &"}}
  returns:
  - {{dynamic_type: "{cpp_type}", type: "{cpp_type}"}}
"#
        ))?);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Binding, Candidate, Rule, RulePipeline};
    use crate::codegen::plan::functions_with_rules;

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

    struct ExcludeDefaultContiguity;

    impl Rule for ExcludeDefaultContiguity {
        fn name(&self) -> &'static str {
            "exclude-default-contiguity"
        }

        fn select(&self, candidate: &Candidate<'_>, selected: bool) -> bool {
            selected && !(candidate.operator == "is_contiguous" && candidate.overload.is_empty())
        }
    }

    #[test]
    fn caller_selection_rule_can_exclude_one_overload_before_lowering() {
        let mut pipeline = RulePipeline::default();
        pipeline.add(ExcludeDefaultContiguity);
        let bindings = functions_with_rules(crate::DECLARATIONS, &pipeline, None).unwrap();
        assert!(!bindings.contains_key("is_contiguous"));
        assert!(bindings.contains_key("is_contiguous_with_memory_format"));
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
