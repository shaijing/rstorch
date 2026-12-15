#![cfg(feature = "codegen")]

use rth_gen::{Candidate, OperatorSelection, Rule, RulePipeline};
use serde_json::Value;

struct Toggle(bool);

impl Rule for Toggle {
    fn name(&self) -> &'static str {
        if self.0 { "restore" } else { "exclude" }
    }

    fn select(&self, _: &Candidate<'_>, _: bool) -> bool {
        self.0
    }
}

const ADD: &str = r#"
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
  returns:
  - {dynamic_type: "at::Tensor"}
"#;

#[test]
fn audit_retains_intermediate_decisions_and_final_names() {
    let mut pipeline = RulePipeline::default();
    pipeline.add(Toggle(false));
    pipeline.add(Toggle(true));
    let text = pipeline.audit(ADD).unwrap();
    assert_eq!(pipeline.audit(ADD).unwrap(), text);
    let doc: Value = serde_json::from_str(&text).unwrap();
    let base = doc["records"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["operator"] == "add" && r["variant"] == "base")
        .unwrap();
    assert_eq!(base["changes"][0]["rule"], "exclude");
    assert_eq!(base["changes"][1]["rule"], "restore");
    assert_eq!(base["decision"], "selected");
    assert_eq!(base["defaults"][0]["value"], 1);
    assert_eq!(base["signature"]["symbol"], "atg_add");
    assert!(base["signature"]["rust"][0].as_str().unwrap().contains("(&self, other: &Tensor)"));
    assert_eq!(base["ast"]["arguments"][2]["default"], "1");
    let filtered =
        pipeline.with_operator_selection(OperatorSelection::from_yaml("operators: {}").unwrap());
    let doc: Value = serde_json::from_str(&filtered.audit(ADD).unwrap()).unwrap();
    for row in doc["records"].as_array().unwrap() {
        assert_eq!(row["reason"], "manifest");
        assert!(row["signature"].is_null());
    }
}

#[test]
fn registered_snapshots_match_manifest() {
    use sha2::{Digest, Sha256};
    let manifest: Value =
        serde_json::from_str(include_str!("../declarations/snapshots.json")).unwrap();
    assert_eq!(manifest.as_object().unwrap().len(), rth_gen::LIBTORCH_RELEASES.len());
    for release in rth_gen::LIBTORCH_RELEASES {
        let hash = Sha256::digest(release.declarations.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>();
        assert_eq!(manifest[format!("v{}", release.number)]["sha256"], hash);
    }
}
