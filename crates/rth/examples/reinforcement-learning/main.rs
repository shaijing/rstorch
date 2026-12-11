mod a2c;
mod ddpg;
mod gym_env;
mod policy_gradient;
mod ppo;
mod vec_gym_env;

use clap::Parser;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
enum Command {
    A2c,
    A2cSample { weight_file: String },
    Pg,
    Ppo,
    PpoSample { weight_file: String },
    Ddpg,
}

fn python_error(error: anyhow::Error) -> cpython::PyErr {
    let gil = cpython::Python::acquire_gil();
    cpython::PyErr::new::<cpython::exc::RuntimeError, _>(gil.python(), format!("{error:#}"))
}

fn main() -> cpython::PyResult<()> {
    let args = Args::parse();
    match args.command {
        Command::A2c => a2c::train(),
        Command::A2cSample { weight_file } => a2c::sample(&weight_file),
        Command::Pg => policy_gradient::run(),
        Command::Ppo => ppo::train(),
        Command::PpoSample { weight_file } => ppo::sample(&weight_file),
        Command::Ddpg => ddpg::run(),
    }
}
