/* Some very simple models trained on the MNIST dataset.
   The 4 following dataset files can be downloaded from http://yann.lecun.com/exdb/mnist/
   These files should be extracted in the 'data' directory.
     train-images-idx3-ubyte.gz
     train-labels-idx1-ubyte.gz
     t10k-images-idx3-ubyte.gz
     t10k-labels-idx1-ubyte.gz
*/

use anyhow::Result;
use clap::Parser;

mod mnist_conv;
mod mnist_linear;
mod mnist_nn;

#[derive(Parser)]
struct Args {
    /// Select the linear, convolutional (conv), or default neural network.
    #[arg(default_value = "nn")]
    model: String,
}

fn main() -> Result<()> {
    let args = Args::parse();
    match args.model.as_str() {
        "linear" => mnist_linear::run(),
        "conv" => mnist_conv::run(),
        _ => mnist_nn::run(),
    }
}
