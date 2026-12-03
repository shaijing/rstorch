/* Training various models on the CIFAR-10 dataset.

   The dataset can be downloaded from https://www.cs.toronto.edu/~kriz/cifar.html, files
   should be placed in the data/ directory.

   The resnet model reaches 95.4% accuracy.
*/

use anyhow::Result;
use rth::nn::{FuncT, ModuleT, SequentialT};
use rth::optim::{
    lr_scheduler::{LrScheduler, Schedule},
    OptimizerConfig, Sgd,
};
use rth::{nn, Device, Tensor};
use rth_vision::transforms::v2::{
    Compose, PaddingMode, RandomCrop, RandomErasing, RandomHorizontalFlip, Transform,
};

fn conv_bn(vs: &nn::Path, c_in: i64, c_out: i64) -> SequentialT {
    let conv2d_cfg = nn::ConvConfig { padding: 1, bias: false, ..Default::default() };
    nn::seq_t()
        .add(nn::conv2d(vs, c_in, c_out, 3, conv2d_cfg))
        .add(nn::batch_norm2d(vs, c_out, Default::default()))
        .add_fn(|x| x.relu())
}

fn layer<'a>(vs: &nn::Path, c_in: i64, c_out: i64) -> FuncT<'a> {
    let pre = conv_bn(&vs.sub("pre"), c_in, c_out);
    let block1 = conv_bn(&vs.sub("b1"), c_out, c_out);
    let block2 = conv_bn(&vs.sub("b2"), c_out, c_out);
    nn::func_t(move |xs, train| {
        let pre = xs.apply_t(&pre, train).max_pool2d_default(2);
        let ys = pre.apply_t(&block1, train).apply_t(&block2, train);
        pre + ys
    })
}

fn fast_resnet(vs: &nn::Path) -> SequentialT {
    nn::seq_t()
        .add(conv_bn(&vs.sub("pre"), 3, 64))
        .add(layer(&vs.sub("layer1"), 64, 128))
        .add(conv_bn(&vs.sub("inter"), 128, 256))
        .add_fn(|x| x.max_pool2d_default(2))
        .add(layer(&vs.sub("layer2"), 256, 512))
        .add_fn(|x| x.max_pool2d_default(4).flat_view())
        .add(nn::linear(vs.sub("linear"), 512, 10, Default::default()))
        .add_fn(|x| x * 0.125)
}

pub fn main() -> Result<()> {
    let m = rth_vision::datasets::cifar::load_dir("data")?;
    let vs = nn::VarStore::new(Device::cuda_if_available());
    let net = fast_resnet(&vs.root());
    let mut opt = Sgd { momentum: 0.9, dampening: 0., wd: 5e-4, nesterov: true }.build(&vs, 0.1)?;
    // Steps count completed epochs, so the new rates take effect at epochs 50 and 100.
    let mut scheduler =
        LrScheduler::new(&mut opt, Schedule::MultiStep { milestones: vec![49, 99], gamma: 0.1 })?;
    let train_transform = Compose::new(vec![
        Box::new(RandomHorizontalFlip::default()),
        Box::new(RandomCrop {
            padding: [4; 4],
            mode: PaddingMode::Reflect,
            ..RandomCrop::new(32, 32)
        }),
        Box::new(RandomErasing {
            p: 1.0,
            scale: [1.0 / 16.0; 2], // An 8×8 patch in a 32×32 image.
            ratio: [1.0; 2],
            ..Default::default()
        }),
    ]);
    for epoch in 1..150 {
        for (bimages, blabels) in m.train_iter(64).shuffle() {
            // Sample the augmentation independently for each image before moving the batch.
            let images = bimages
                .f_unbind(0)?
                .iter()
                .map(|image| train_transform.apply(image))
                .collect::<rth::Result<Vec<_>>>()?;
            let bimages = Tensor::f_stack(&images, 0)?.to_device(vs.device());
            let blabels = blabels.to_device(vs.device());
            let loss = net.forward_t(&bimages, true).cross_entropy_for_logits(&blabels);
            opt.backward_step(&loss);
        }
        let test_accuracy =
            net.batch_accuracy_for_logits(&m.test_images, &m.test_labels, vs.device(), 512);
        let lr = scheduler.last_lrs()[0];
        println!("epoch: {epoch:4} test acc: {:5.2}% lr: {lr:.3}", 100. * test_accuracy);
        scheduler.step(&mut opt)?;
    }
    Ok(())
}
