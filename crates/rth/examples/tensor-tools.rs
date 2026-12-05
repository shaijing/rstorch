// A small tensor tool utility.
//
// - List the content of some npy/npz/ot file.
//     tensor-tools ls a.npy b.npz c.ot
//
// - Convert a npz file to an ot file.
//     tensor-tools cp src.npz dst.ot
//   Or the other way around.
//     tensor-tools cp src.ot dst.npz

use anyhow::{Result, bail};
use clap::Parser;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
enum Command {
    /// List the tensors stored in the given files.
    Ls { filenames: Vec<String> },
    /// Convert a tensor file to another format.
    Cp { src_filename: String, dst_filename: String },
}

pub fn main() -> Result<()> {
    let args = Args::parse();
    match args.command {
        Command::Ls { filenames } => {
            for filename in &filenames {
                if filename.ends_with(".npy") {
                    let tensor = rth::Tensor::read_npy(filename)?;
                    println!("{filename}: {tensor:?}");
                } else if filename.ends_with(".npz") {
                    let tensors = rth::Tensor::read_npz(filename)?;
                    for (name, tensor) in tensors.iter() {
                        println!("{filename}: {name} {tensor:?}")
                    }
                } else if filename.ends_with(".safetensors") {
                    let tensors = rth::Tensor::read_safetensors(filename)?;
                    for (name, tensor) in tensors.iter() {
                        println!("{filename}: {name} {tensor:?}")
                    }
                } else if filename.ends_with(".ot") {
                    let tensors = rth::Tensor::load_multi(filename)?;
                    for (name, tensor) in tensors.iter() {
                        println!("{filename}: {name} {tensor:?}")
                    }
                } else if filename.ends_with(".bin") || filename.ends_with(".zip") {
                    let tensors = rth::Tensor::loadz_multi(filename)?;
                    for (name, tensor) in tensors.iter() {
                        println!("{filename}: {name} {tensor:?}")
                    }
                } else {
                    bail!("unhandled file {}", filename);
                }
            }
        }
        Command::Cp { src_filename, dst_filename } => {
            let tensors = if src_filename.ends_with(".npz") {
                rth::Tensor::read_npz(&src_filename)?
            } else if src_filename.ends_with(".safetensors") {
                rth::Tensor::read_safetensors(&src_filename)?
            } else if src_filename.ends_with(".ot") {
                rth::Tensor::load_multi(&src_filename)?
            } else if src_filename.ends_with(".bin") || src_filename.ends_with(".zip") {
                rth::Tensor::loadz_multi(&src_filename)?
            } else {
                bail!("unhandled file {}", src_filename)
            };
            for (name, tensor) in tensors.iter() {
                println!("{src_filename}: {name} {tensor:?}")
            }
            if dst_filename.ends_with(".npz") {
                rth::Tensor::write_npz(&tensors, dst_filename)?
            } else if dst_filename.ends_with(".safetensors") {
                rth::Tensor::write_safetensors(&tensors, dst_filename)?
            } else if dst_filename.ends_with(".ot") {
                rth::Tensor::save_multi(&tensors, dst_filename)?
            } else {
                bail!("unhandled file {}", dst_filename)
            };
        }
    }

    Ok(())
}
