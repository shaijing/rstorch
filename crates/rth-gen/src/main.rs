use rth_gen::{OperatorSelection, RulePipeline};
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: rth-gen DECLARATIONS_YAML (OUTPUT_DIRECTORY [--report] | --check | --audit) [--operator-selection YAML]";
    let mut args = std::env::args_os().skip(1);
    let input = PathBuf::from(args.next().ok_or(USAGE)?);
    let target = args.next().ok_or(USAGE)?;
    let audit = target == "--audit";
    let out = (!audit && target != "--check").then(|| PathBuf::from(target));
    let mut report = false;
    let mut selection = None;
    while let Some(flag) = args.next() {
        if flag == "--report" && !report && out.is_some() {
            report = true;
        } else if flag == "--operator-selection" && selection.is_none() {
            selection = Some(PathBuf::from(args.next().ok_or(USAGE)?));
        } else {
            return Err(USAGE.into());
        }
    }

    let declarations =
        std::fs::read_to_string(&input).map_err(|err| format!("{}: {err}", input.display()))?;
    let mut pipeline = RulePipeline::for_declarations(&declarations);
    if let Some(path) = selection {
        let yaml =
            std::fs::read_to_string(&path).map_err(|err| format!("{}: {err}", path.display()))?;
        let selection = OperatorSelection::from_yaml(&yaml)
            .map_err(|err| format!("{}: {err}", path.display()))?;
        pipeline = pipeline.with_operator_selection(selection);
    }
    let result = match out {
        Some(out) if report => pipeline.generate_with_report(&declarations, &out).map(Some),
        Some(out) => pipeline.generate(&declarations, &out).map(|()| None),
        None if audit => pipeline.audit(&declarations).map(Some),
        None => pipeline.analyze(&declarations).map(Some),
    };
    if let Some(report) = result.map_err(|err| format!("{}: {err}", input.display()))? {
        use std::io::Write as _;
        std::io::stdout().lock().write_all(report.as_bytes())?;
    }
    Ok(())
}
