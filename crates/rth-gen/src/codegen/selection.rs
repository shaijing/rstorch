//! Select emitted bindings by dispatcher identity.

use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

/// A selective-build allowlist using the operator keys and overload flags
/// from torchgen. Entries select generated bindings, including expanded
/// Rust variants of the same dispatcher overload.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperatorSelection {
    #[serde(default)]
    include_all_operators: bool,
    #[serde(default)]
    operators: BTreeMap<String, OperatorOptions>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OperatorOptions {
    #[serde(default = "include_all_overloads")]
    include_all_overloads: bool,
}

fn include_all_overloads() -> bool {
    true
}

impl OperatorSelection {
    /// Parses `include_all_operators` and `operators` from YAML. A key such
    /// as `aten::add.Tensor` selects that exact overload. A base key such
    /// as `aten::add` selects all overloads unless its flag is false.
    pub fn from_yaml(yaml: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let selection: Self = serde_yaml::from_str(yaml)?;
        for key in selection.operators.keys() {
            let valid_identifier = |part: &str| {
                let mut bytes = part.bytes();
                bytes.next().is_some_and(|c| c.is_ascii_alphabetic() || c == b'_')
                    && bytes.all(|c| c.is_ascii_alphanumeric() || c == b'_')
            };
            let valid = key.strip_prefix("aten::").is_some_and(|name| {
                if let Some((operator, overload)) = name.split_once('.') {
                    valid_identifier(operator) && valid_identifier(overload)
                } else {
                    valid_identifier(name)
                }
            });
            if !valid {
                return Err(format!("invalid ATen dispatcher operator name {key:?}").into());
            }
        }
        Ok(selection)
    }

    pub(crate) fn includes(&self, operator: &str, overload: &str) -> bool {
        if self.include_all_operators {
            return true;
        }
        let base = format!("aten::{operator}");
        if overload.is_empty() {
            return self.operators.contains_key(&base);
        }
        self.operators.contains_key(&format!("{base}.{overload}"))
            || self.operators.get(&base).is_some_and(|options| options.include_all_overloads)
    }

    pub(crate) fn verify_available(
        &self,
        available: &BTreeSet<(String, String)>,
    ) -> Result<(), String> {
        if self.include_all_operators {
            return Ok(());
        }
        let missing: Vec<_> = self
            .operators
            .iter()
            .filter_map(|(key, options)| {
                let Some(name) = key.strip_prefix("aten::") else {
                    return Some(key.as_str());
                };
                let (operator, overload) = name.split_once('.').unwrap_or((name, ""));
                let identity = (operator.to_owned(), overload.to_owned());
                let found = if overload.is_empty() && options.include_all_overloads {
                    available.range(identity..).next().is_some_and(|(op, _)| op == operator)
                } else {
                    available.contains(&identity)
                };
                (!found).then_some(key.as_str())
            })
            .collect();
        if missing.is_empty() {
            Ok(())
        } else {
            Err(format!("no supported binding for selected operator(s): {}", missing.join(", ")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::OperatorSelection;
    use crate::{RulePipeline, codegen::plan::functions_with_rules};

    const OVERLOADS: &str = r#"
- name: example
  operator_name: example
  overload_name: A
  deprecated: false
  method_of: [namespace]
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  returns:
  - {dynamic_type: "at::Tensor"}
- name: example
  operator_name: example
  overload_name: B
  deprecated: false
  method_of: [namespace]
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  - {name: other, dynamic_type: "at::Tensor"}
  returns:
  - {dynamic_type: "at::Tensor"}
"#;

    fn pipeline(yaml: &str) -> RulePipeline {
        RulePipeline::default().with_operator_selection(OperatorSelection::from_yaml(yaml).unwrap())
    }

    #[test]
    fn exact_selection_keeps_the_full_build_symbol() {
        let mut report = String::new();
        let bindings = functions_with_rules(
            OVERLOADS,
            &pipeline("operators: {aten::example.B: {}}"),
            Some(&mut report),
        )
        .unwrap();
        assert!(bindings.keys().map(String::as_str).eq(["example_b"]));
        assert!(report.contains("example\tA\tbase\tfiltered"));
        assert!(report.contains("example\tB\tbase\tselected"));
    }

    #[test]
    fn family_selection_includes_overloads_and_exact_base_checks_availability() {
        let bindings = functions_with_rules(
            OVERLOADS,
            &pipeline("operators: {aten::example: {include_all_overloads: true}}"),
            None,
        )
        .unwrap();
        assert!(bindings.keys().map(String::as_str).eq(["example", "example_b"]));
        let error = functions_with_rules(
            OVERLOADS,
            &pipeline(
                "operators: {aten::example: {include_all_overloads: false}, aten::absent: {}}",
            ),
            None,
        )
        .err()
        .unwrap();
        assert!(error.to_string().contains("aten::absent, aten::example"));
    }

    #[test]
    fn rejects_malformed_operator_manifests() {
        assert!(OperatorSelection::from_yaml("opertors: {}").is_err());
        assert!(OperatorSelection::from_yaml("operators: {example: {}}").is_err());
        assert!(OperatorSelection::from_yaml("operators: {aten::example.A.B: {}}").is_err());
        assert!(
            OperatorSelection::from_yaml(
                "operators: {aten::example: {include_all_overload: false}}"
            )
            .is_err()
        );
    }

    #[test]
    fn analysis_reports_selected_tensor_base_method() {
        let report = pipeline("operators: {aten::grad: {}}").analyze("[]").unwrap();
        assert!(report.contains("grad\t\tbase\tselected"));
    }
}
