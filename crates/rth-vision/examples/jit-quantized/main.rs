// This example illustrates how to use a quantized PyTorch model trained and
// exported using the Python JIT API.
// See https://pytorch.org/tutorials/advanced/cpp_export.html and
// https://pytorch.org/docs/stable/quantization.html for more details.
use anyhow::{Context, Result};
use clap::Parser;
use rth_vision::datasets::imagenet;
use std::time::Instant;

const NRUNS: i32 = 10;

#[derive(Clone, clap::ValueEnum)]
enum QuantizationEngine {
    Fbgemm,
    Qnnpack,
}

#[derive(Parser)]
struct Args {
    model_file: std::path::PathBuf,
    image_file: std::path::PathBuf,
    qengine: Option<QuantizationEngine>,
}

pub fn main() -> Result<()> {
    let Args { model_file, image_file, qengine } = Args::parse();
    match qengine {
        Some(QuantizationEngine::Fbgemm) => rth::QEngine::FBGEMM.set()?,
        Some(QuantizationEngine::Qnnpack) => rth::QEngine::QNNPACK.set()?,
        None => (),
    }

    // Load the image file and resize it to the usual imagenet dimension of 224x224.
    let image = imagenet::load_image_and_resize224(image_file)?;

    // Load the Python saved module.
    let model = rth::CModule::load(model_file)?;

    // Measure the average inference time.
    let now = Instant::now();
    for _ in 1..NRUNS {
        let _output = image.unsqueeze(0).apply(&model);
    }
    println!("Mean Inference Time: {} ms", now.elapsed().as_millis() / NRUNS as u128);

    // Apply the forward pass of the model to get the logits.
    let output = image.unsqueeze(0).apply(&model).softmax(-1, rth::Kind::Float);

    // Print the top 5 categories for this image.
    println!("Top 5 Predictions:");
    for (probability, class) in
        imagenet::try_top(&output, 5).context("rank ImageNet predictions")?.iter()
    {
        println!("{:50} {:5.2}%", class, 100.0 * probability)
    }
    Ok(())
}
