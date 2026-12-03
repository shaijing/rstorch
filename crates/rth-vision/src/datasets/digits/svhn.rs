//! Street View House Numbers dataset.

use std::path::Path;

use rth::{Result, Tensor};

use super::{invalid, DigitDataset};
use crate::datasets::mat;
use crate::datasets::resources::{download_url, Checksum};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvhnSplit {
    Train,
    Test,
    Extra,
}

impl DigitDataset {
    /// Opens the SVHN MATLAB file for the selected split. Label 10 maps to zero.
    pub fn svhn(root: impl AsRef<Path>, split: SvhnSplit, download: bool) -> Result<Self> {
        let root = root.as_ref();
        let (filename, checksum) = match split {
            SvhnSplit::Train => ("train_32x32.mat", "e26dedcc434d2e4c54c9b2d4a06d8373"),
            SvhnSplit::Test => ("test_32x32.mat", "eb5a983be6a315427106f1b164d9cef3"),
            SvhnSplit::Extra => ("extra_32x32.mat", "a93ce644f1a588dc4d68dda5feec44a7"),
        };
        let path = root.join(filename);
        if download {
            download_url(
                &format!("http://ufldl.stanford.edu/housenumbers/{filename}"),
                &path,
                Some(Checksum::Md5(checksum)),
            )?;
        }

        let mut fields = mat::read(&path)?;
        let images = fields.remove("X").ok_or_else(|| invalid("SVHN file has no X array"))?;
        let [32, 32, 3, len] = images.dims.as_slice() else {
            return Err(invalid("SVHN X array must have shape [32, 32, 3, samples]"));
        };
        let len = i64::try_from(*len).map_err(|_| invalid("too many SVHN samples"))?;
        let mut labels =
            fields.remove("y").ok_or_else(|| invalid("SVHN file has no y array"))?.integers()?;
        if labels.len() as i64 != len || labels.iter().any(|label| !(1..=10).contains(label)) {
            return Err(invalid("SVHN file must have one digit label per image in 1..=10"));
        }
        for label in &mut labels {
            if *label == 10 {
                *label = 0;
            }
        }

        // MATLAB stores the first dimension contiguously. Restore H,W order.
        let pixels = images.bytes()?;
        if pixels.len().checked_div(32 * 32 * 3) != Some(len as usize)
            || pixels.len() % (32 * 32 * 3) != 0
        {
            return Err(invalid("SVHN image bytes do not match the sample shape"));
        }
        let images = Tensor::f_from_slice(pixels)?.f_view([len, 3, 32, 32])?.f_transpose(2, 3)?;
        Self::tensors(images, Tensor::f_from_slice(&labels)?)
    }
}
