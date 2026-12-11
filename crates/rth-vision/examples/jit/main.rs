// This example illustrates how to use a PyTorch model trained and exported using the
// Python JIT API.
// See https://pytorch.org/tutorials/advanced/cpp_export.html for more details.
use anyhow::{Context, Result};
use clap::Parser;
use rth_vision::datasets::imagenet;

#[derive(Parser)]
struct Args {
    model_file: std::path::PathBuf,
    image_file: std::path::PathBuf,
}

pub fn main() -> Result<()> {
    let Args { model_file, image_file } = Args::parse();
    // Load the image file and resize it to the usual imagenet dimension of 224x224.
    let image = imagenet::load_image_and_resize224(image_file)?;

    // Load the Python saved module.
    let model = rth::CModule::load(model_file)?;

    // Apply the forward pass of the model to get the logits.
    let output = image.unsqueeze(0).apply(&model).softmax(-1, rth::Kind::Float);

    // Print the top 5 categories for this image.
    for (probability, class) in
        imagenet::try_top(&output, 5).context("rank ImageNet predictions")?.iter()
    {
        println!("{:50} {:5.2}%", class, 100.0 * probability)
    }
    Ok(())
}
