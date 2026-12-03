// This example is useful to check for memory leaks.
// A large number of tensors are created either on the cpu or on the gpu and one
// can monitor the main memory usage or the gpu memory at the same time.
use clap::Parser;
use rth::Tensor;

#[derive(Clone, clap::ValueEnum)]
enum DeviceArg {
    Cpu,
    Gpu,
}

#[derive(Parser)]
struct Args {
    #[arg(default_value = "cpu")]
    device: DeviceArg,
}

fn main() {
    let args = Args::parse();
    let device = match args.device {
        DeviceArg::Cpu => rth::Device::Cpu,
        DeviceArg::Gpu => rth::Device::Cuda(0),
    };
    let slice = vec![0; 1_000_000];
    for i in 1..1_000_000 {
        let t = Tensor::from_slice(&slice).to_device(device);
        println!("{} {:?}", i, t.size())
    }
}
