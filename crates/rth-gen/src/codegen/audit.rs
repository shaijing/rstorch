//! Opt-in review data. Keep the normal build and the legacy TSV independent.
use super::{
    RulePipeline, abi, model::Function, namespace_operator, plan, rust_method_name, rust_name,
    schema::Declaration, schema_ast::FunctionSchema,
};
use serde::Serialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Decision {
    Selected,
    Filtered,
    Skipped,
}

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Reason {
    Supported,
    Manifest,
    Policy,
    Deprecated,
    CallTarget,
    ReturnType,
    ArgumentType,
    NonTrailingDefault,
}

pub(super) struct Skip(pub Reason, pub String);

#[derive(Serialize)]
pub(super) struct Record {
    namespace: &'static str,
    operator: String,
    overload: String,
    variant: String,
    schema: Option<String>,
    ast: Value,
    pub decision: Decision,
    pub reason: Reason,
    pub detail: Option<String>,
    pub changes: Vec<Value>,
    cpp_defaults: std::collections::BTreeMap<String, Value>,
    pub defaults: Vec<Value>,
    signature: Option<Value>,
}

impl Record {
    pub fn new(
        operator: &str,
        overload: &str,
        variant: Option<&str>,
        decl: Option<&Declaration>,
    ) -> Result<Self, String> {
        let schema = decl.and_then(|d| d.schema_string.clone());
        let ast =
            if let Some(s) = &schema { json!(FunctionSchema::parse(s)?) } else { Value::Null };
        Ok(Self {
            namespace: if decl.is_some() { "aten" } else { "builtin" },
            operator: operator.into(),
            overload: overload.into(),
            variant: variant.unwrap_or("base").into(),
            schema,
            ast,
            decision: Decision::Selected,
            reason: Reason::Supported,
            detail: None,
            changes: vec![],
            cpp_defaults: decl
                .into_iter()
                .flat_map(|d| &d.arguments)
                .filter_map(|arg| arg.default.as_ref().map(|v| (arg.name.clone(), json!(v))))
                .collect(),
            defaults: vec![],
            signature: None,
        })
    }

    pub fn omitted(&mut self, parameter: &str, ty: &str, reason: &str) {
        self.defaults.push(json!({
            "parameter": parameter, "type": ty, "reason": reason,
            "source": "cpp", "value": self.cpp_defaults.get(parameter),
        }));
    }

    fn key(&self) -> (&str, &str, &str, &str) {
        (self.namespace, &self.operator, &self.overload, &self.variant)
    }

    pub fn finish(&mut self, name: &str, f: &Function, selected: bool) {
        if !selected {
            self.decision = Decision::Filtered;
            self.reason = Reason::Manifest;
            return;
        }
        let mut rust = Vec::new();
        let args = f.rust_decl(f.receiver());
        for fallible in [false, true] {
            let method = rust_method_name(f, &rust_name(name), fallible);
            let generics = f.generics();
            let returns = f.returns.rust(fallible);
            rust.push(format!("Tensor::{method}{generics}({args}){returns}"));
            if let Some((module, op)) = namespace_operator(name) {
                let op = rust_name(op);
                let prefix = if fallible { "f_" } else { "" };
                let args = args.replacen("&mut self", "input: &mut Tensor", 1).replacen(
                    "&self",
                    "input: &Tensor",
                    1,
                );
                rust.push(format!("{module}::{prefix}{op}{generics}({args}){returns}"));
            }
        }
        let abi = abi::Signature::lower(f);
        self.signature = Some(json!({
            "rust": rust,
            "symbol": format!("atg_{name}"),
            "abi": abi.cpp(name, false),
            "cpp": f.cpp_overload(),
            "call": f.cpp_call(),
        }));
    }
}

impl RulePipeline {
    /// Return deterministic JSON including selection changes and resolved public signatures.
    pub fn audit(&self, yaml: &str) -> Result<String, Box<dyn std::error::Error>> {
        let mut records = Vec::new();
        plan::collect(yaml, self, None, Some(&mut records))?;
        records.sort_by(|a, b| a.key().cmp(&b.key()));
        let version =
            crate::LIBTORCH_RELEASES.iter().find(|r| r.declarations == yaml).map(|r| r.number);
        let sha256 =
            Sha256::digest(yaml.as_bytes()).iter().map(|b| format!("{b:02x}")).collect::<String>();
        #[derive(Serialize)]
        struct Report<'a> {
            format: u8,
            version: Option<&'a str>,
            sha256: String,
            records: Vec<Record>,
        }
        Ok(serde_json::to_string(&Report { format: 1, version, sha256, records })? + "\n")
    }
}
