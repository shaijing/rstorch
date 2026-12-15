#![cfg(feature = "codegen")]

use rth_gen::RulePipeline;

const INPUT: &str = r#"
- name: add
  operator_name: add
  overload_name: Tensor
  deprecated: false
  method_of: [namespace]
  schema_string: aten::add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) -> Tensor
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  - {name: other, dynamic_type: "at::Tensor"}
  - {name: alpha, dynamic_type: "const at::Scalar &", default: 1}
  schema_order_arguments:
  - {name: self}
  - {name: other}
  - {name: alpha, kwarg_only: true, default: 1, dynamic_type: "const at::Scalar &"}
  returns:
  - {dynamic_type: "at::Tensor"}
"#;

#[test]
fn conflicts_fail_before_writing() {
    let pipeline = RulePipeline::default();
    pipeline.analyze(INPUT).unwrap();
    let out = std::env::temp_dir().join(format!("rth-gen-schema-{}", std::process::id()));
    assert!(!out.exists());
    for (from, to, detail) in [
        ("Scalar alpha", "bool alpha", "argument alpha"),
        (
            "alpha, dynamic_type: \"const at::Scalar &\"",
            "alpha, dynamic_type: bool",
            "argument alpha",
        ),
        ("alpha, kwarg_only", "alpha, type: double, kwarg_only", "argument alpha"),
        ("Tensor other", "Tensor? other", "is_nullable"),
        ("-> Tensor", "-> int", "return 0"),
        ("-> Tensor", "-> Tensor?", "optional return"),
    ] {
        let mut yaml = INPUT.replace(from, to);
        if to == "Tensor? other" {
            yaml = yaml.replace("other, dynamic_type", "other, is_nullable: false, dynamic_type");
        }
        let err = pipeline.generate(&yaml, &out).unwrap_err().to_string();
        assert!(err.contains("add.Tensor") && err.contains(detail), "{err}");
        assert!(!out.exists());
    }
}

#[test]
fn list_shape_and_element_optionality_are_distinct() {
    let pipeline = RulePipeline::default();
    let yaml = INPUT.replace("Tensor other", "bool[3] other").replace(
        "other, dynamic_type: \"at::Tensor\"",
        "other, size: 3, dynamic_type: '::std::array<bool,3>'",
    );
    pipeline.analyze(&yaml).unwrap();
    for bad in [yaml.replace("size: 3", "size: 2"), yaml.replace("bool,3", "bool,2")] {
        assert!(pipeline.analyze(&bad).unwrap_err().to_string().contains("argument other"));
    }
    let yaml = INPUT.replace("Tensor other", "Tensor?[] other").replace(
        "other, dynamic_type: \"at::Tensor\"",
        "other, is_nullable: true, dynamic_type: 'const c10::List<::std::optional<at::Tensor>> &'",
    );
    pipeline.analyze(&yaml).unwrap();
    assert!(pipeline.analyze(&yaml.replace("Tensor?[]", "Tensor[]?")).is_err());
    assert!(
        pipeline
            .analyze(&INPUT.replace("-> Tensor", "-> Tensor?[]"))
            .unwrap_err()
            .to_string()
            .contains("unsupported optional return")
    );
}

#[test]
fn legacy_list_spelling_cannot_select_tensor_list_transport() {
    let yaml = r#"
- name: legacy
  operator_name: legacy
  overload_name: ""
  deprecated: false
  method_of: [namespace]
  arguments: []
  returns:
  - {dynamic_type: "dynamic_type: const c10::List<c10::optional<Tensor>> &"}
"#;
    let report = RulePipeline::default().analyze(yaml).unwrap();
    assert!(report.contains("unchecked"));
    assert!(report.contains("unsupported return type"));
}
