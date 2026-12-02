use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: rth-gen DECLARATIONS_YAML OUTPUT_DIRECTORY [--report]";
    let mut args = std::env::args_os().skip(1);
    let input = PathBuf::from(args.next().ok_or(USAGE)?);
    let out = PathBuf::from(args.next().ok_or(USAGE)?);
    let report = match args.next() {
        Some(flag) if flag == "--report" => true,
        None => false,
        _ => return Err(USAGE.into()),
    };
    if args.next().is_some() {
        return Err(USAGE.into());
    }

    let declarations =
        std::fs::read_to_string(&input).map_err(|err| format!("{}: {err}", input.display()))?;
    std::fs::create_dir_all(&out)?;
    if report {
        let report = rth_gen::generate_with_report(&declarations, &out)
            .map_err(|err| format!("{}: {err}", input.display()))?;
        use std::io::Write;
        std::io::stdout().lock().write_all(report.as_bytes())?;
    } else {
        rth_gen::generate(&declarations, &out)
            .map_err(|err| format!("{}: {err}", input.display()))?;
    }
    Ok(())
}
