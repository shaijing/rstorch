//! Preparation of official classification and annotation dataset releases.
use std::fs::{self, File};
use std::io;
use std::path::Path;

use rth::Result;

use super::annotated::LfwAlignment;
use super::classification::{
    ImagenetteSize, InaturalistVersion, Places365Split, TrainTest, TrainValTest,
};
use super::resources::{self, Checksum};

#[derive(Clone, Copy, Debug)]
pub enum CocoSplit {
    Train,
    Val,
}

#[derive(Clone, Copy, Debug)]
pub enum VocRelease {
    Year2007,
    Test2007,
    Year2008,
    Year2009,
    Year2010,
    Year2011,
    Year2012,
}

#[derive(Clone, Copy, Debug)]
pub enum PhotoTourRelease {
    Liberty,
    Notredame,
    Yosemite,
    LibertyHarris,
    NotredameHarris,
    YosemiteHarris,
}

/// Official releases supported by the archive preparation API.
#[derive(Clone, Copy, Debug)]
pub enum OfficialDataset {
    Cifar10Binary,
    Cifar10Python,
    Cifar100Binary,
    Cifar100Python,
    Stl10,
    Caltech101,
    Caltech256,
    Imagenette(ImagenetteSize),
    Inaturalist(InaturalistVersion),
    Flowers102,
    Food101,
    OxfordIiitPet,
    FgvcAircraft,
    Gtsrb(TrainTest),
    Country211,
    Dtd,
    EuroSat,
    Places365 { split: Places365Split, small: bool },
    Sun397,
    Clevr,
    Coco2017(CocoSplit),
    Voc(VocRelease),
    Sbd,
    SbdTrainNoVal,
    Kitti,
    RenderedSst2,
    CityscapesFine,
    CityscapesCoarse,
    StanfordCars,
    Pcam(TrainValTest),
    CelebA,
    WiderFace(TrainValTest),
    Fer2013,
    SbuAnnotations,
    Lfw(LfwAlignment),
    PhotoTour(PhotoTourRelease),
    Flickr8k,
    Flickr30k,
}

impl OfficialDataset {
    /// Downloads public resources and prepares them for the existing dataset loaders.
    ///
    /// Downloads are cached under `.archives` in the dataset root. For releases
    /// that require a manual download, use [Self::prepare] with the local files.
    pub fn download(self, root: impl AsRef<Path>) -> Result<()> {
        let root = root.as_ref();
        self.install(root, &root.join(".archives"), true)
    }

    /// Checks and prepares official resources already present in the given directory.
    pub fn prepare(self, root: impl AsRef<Path>, archives: impl AsRef<Path>) -> Result<()> {
        self.install(root.as_ref(), archives.as_ref(), false)
    }

    /// Returns the filenames required by [Self::prepare].
    pub fn archive_filenames(self) -> Vec<&'static str> {
        self.resources().into_iter().map(|resource| resource.name).collect()
    }

    fn install(self, root: &Path, archives: &Path, download: bool) -> Result<()> {
        let resources = self.resources();
        // Check all inputs before extracting any files from a multi-part release.
        for resource in &resources {
            let path = archives.join(resource.name);
            let checksum = (!resource.md5.is_empty()).then_some(Checksum::Md5(resource.md5));
            if download && !resource.url.is_empty() {
                resources::download_url(resource.url, &path, checksum)?;
            } else if !path.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("missing official dataset file {}", path.display()),
                )
                .into());
            } else if let Some(checksum) = checksum {
                if !resources::check_integrity(&path, checksum)? {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("checksum mismatch for {}", path.display()),
                    )
                    .into());
                }
            }
        }
        for resource in &resources {
            resource.install(root, &archives.join(resource.name))?;
        }
        Ok(())
    }

    fn resources(self) -> Vec<Resource> {
        use OfficialDataset::*;
        match self {
            Cifar10Python => vec![Resource::archive(
                "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
                "cifar-10-python.tar.gz",
                "c58f30108f718f92721af3b95e74349a",
                "",
            )],
            Cifar10Binary => vec![Resource::archive(
                "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                "cifar-10-binary.tar.gz",
                "c32a1d4ab5d03f1284b67883e8d87530",
                "",
            )],
            Cifar100Python => vec![Resource::archive(
                "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
                "cifar-100-python.tar.gz",
                "eb9058c3a382ffc7106e4002c42a8d85",
                "",
            )],
            Cifar100Binary => vec![Resource::archive(
                "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
                "cifar-100-binary.tar.gz",
                "03b5dce01913d631647c71ecec9e9cb8",
                "",
            )],
            Stl10 => vec![Resource::archive(
                "https://ai.stanford.edu/~acoates/stl10/stl10_binary.tar.gz",
                "stl10_binary.tar.gz",
                "91f7769df0f17e558f3565bffb0c7dfb",
                "",
            )],
            Caltech101 => vec![Resource::caltech(
                "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip",
                "caltech-101.zip",
                "3138e1922a9193bfa496528edbbc45d0",
                "caltech101",
            )],
            Caltech256 => vec![Resource::archive(
                "https://data.caltech.edu/records/nyy15-4j048/files/256_ObjectCategories.tar",
                "256_ObjectCategories.tar",
                "67b4f42ca05d46448c6bb8ecd2220f6d",
                "caltech256",
            )],
            Imagenette(ImagenetteSize::Full) => vec![Resource::archive(
                "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2.tgz",
                "imagenette2.tgz",
                "fe2fc210e6bb7c5664d602c3cd71e612",
                "",
            )],
            Imagenette(ImagenetteSize::Px320) => vec![Resource::archive(
                "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
                "imagenette2-320.tgz",
                "3df6f0d01a2c9592104656642f5e78a3",
                "",
            )],
            Imagenette(ImagenetteSize::Px160) => vec![Resource::archive(
                "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz",
                "imagenette2-160.tgz",
                "e793b78cc4c9e9a4ccc0c1155377a412",
                "",
            )],
            Inaturalist(InaturalistVersion::V2017) => vec![Resource::rename(
                "https://ml-inat-competition-datasets.s3.amazonaws.com/2017/train_val_images.tar.gz",
                "train_val_images.tar.gz",
                "7c784ea5e424efaec655bd392f87301f",
                "2017",
            )],
            Inaturalist(InaturalistVersion::V2018) => vec![Resource::rename(
                "https://ml-inat-competition-datasets.s3.amazonaws.com/2018/train_val2018.tar.gz",
                "train_val2018.tar.gz",
                "b1c6952ce38f31868cc50ea72d066cc3",
                "2018",
            )],
            Inaturalist(InaturalistVersion::V2019) => vec![Resource::rename(
                "https://ml-inat-competition-datasets.s3.amazonaws.com/2019/train_val2019.tar.gz",
                "train_val2019.tar.gz",
                "c60a6e2962c9b8ccbd458d12c8582644",
                "2019",
            )],
            Inaturalist(InaturalistVersion::Train2021) => vec![Resource::rename(
                "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train.tar.gz",
                "train.tar.gz",
                "e0526d53c7f7b2e3167b2b43bb2690ed",
                "2021_train",
            )],
            Inaturalist(InaturalistVersion::TrainMini2021) => vec![Resource::rename(
                "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train_mini.tar.gz",
                "train_mini.tar.gz",
                "db6ed8330e634445efc8fec83ae81442",
                "2021_train_mini",
            )],
            Inaturalist(InaturalistVersion::Val2021) => vec![Resource::rename(
                "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.tar.gz",
                "val.tar.gz",
                "f6f6e0e242e3d4c9569ba56400938afc",
                "2021_valid",
            )],
            Flowers102 => vec![
                Resource::archive(
                    "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz",
                    "102flowers.tgz",
                    "52808999861908f626f3c1f4e79d11fa",
                    "flowers-102",
                ),
                Resource::file(
                    "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat",
                    "imagelabels.mat",
                    "e0620be6f572b9609742df49c70aed4d",
                    "flowers-102",
                ),
                Resource::file(
                    "https://www.robots.ox.ac.uk/~vgg/data/flowers/102/setid.mat",
                    "setid.mat",
                    "a5357ecc9cb78c4bef273ce3793fc85c",
                    "flowers-102",
                ),
            ],
            Food101 => vec![Resource::archive(
                "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz",
                "food-101.tar.gz",
                "85eeb15f3717b99a5da872d97d918f87",
                "",
            )],
            Dtd => vec![Resource::archive(
                "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz",
                "dtd-r1.0.1.tar.gz",
                "fff73e5086ae6bdbea199a49dfb8a4c1",
                "dtd",
            )],
            Country211 => vec![Resource::archive(
                "https://openaipublic.azureedge.net/clip/data/country211.tgz",
                "country211.tgz",
                "84988d7644798601126c29e9877aab6a",
                "",
            )],
            Clevr => vec![Resource::archive(
                "https://dl.fbaipublicfiles.com/clevr/CLEVR_v1.0.zip",
                "CLEVR_v1.0.zip",
                "b11922020e72d0cd9154779b2d3d07d2",
                "clevr",
            )],
            RenderedSst2 => vec![Resource::archive(
                "https://openaipublic.azureedge.net/clip/data/rendered-sst2.tgz",
                "rendered-sst2.tgz",
                "2384d08e9dcfa4bd55b324e610496ee5",
                "",
            )],
            FgvcAircraft => vec![Resource::archive(
                "https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz",
                "fgvc-aircraft-2013b.tar.gz",
                "",
                "",
            )],
            Sun397 => vec![Resource::archive(
                "https://vision.princeton.edu/projects/2010/SUN/SUN397.tar.gz",
                "SUN397.tar.gz",
                "8ca2778205c41d23104230ba66911c7a",
                "",
            )],
            EuroSat => vec![Resource::archive(
                "https://huggingface.co/datasets/torchgeo/eurosat/resolve/c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip",
                "EuroSAT.zip",
                "c8fa014336c82ac7804f0398fcb19387",
                "eurosat",
            )],
            OxfordIiitPet => vec![
                Resource::archive(
                    "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz",
                    "images.tar.gz",
                    "5c4f3ee8e5d25df40f4fd59a7f44e54c",
                    "oxford-iiit-pet",
                ),
                Resource::archive(
                    "https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz",
                    "annotations.tar.gz",
                    "95a8c909bbe2e81eed6a22bccdf3f68f",
                    "oxford-iiit-pet",
                ),
            ],
            Gtsrb(TrainTest::Train) => vec![Resource::archive(
                "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB-Training_fixed.zip",
                "GTSRB-Training_fixed.zip",
                "513f3c79a4c5141765e10e952eaa2478",
                "gtsrb",
            )],
            Gtsrb(TrainTest::Test) => vec![
                Resource::archive(
                    "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip",
                    "GTSRB_Final_Test_Images.zip",
                    "c7e4e6327067d32654124b0fe9e82185",
                    "gtsrb",
                ),
                Resource::archive(
                    "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip",
                    "GTSRB_Final_Test_GT.zip",
                    "fe31e9c9270bbcd7b84b7f21a9d9d9e5",
                    "gtsrb",
                ),
            ],
            Sbd => vec![SBD],
            SbdTrainNoVal => vec![
                SBD,
                Resource::file(
                    "",
                    "train_noval.txt",
                    "79bff800c5f0b1ec6b21080a3c066722",
                    "benchmark_RELEASE/dataset",
                ),
            ],
            Kitti => vec![
                Resource::archive(
                    "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_image_2.zip",
                    "data_object_image_2.zip",
                    "",
                    "",
                ),
                Resource::archive(
                    "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_object_label_2.zip",
                    "data_object_label_2.zip",
                    "",
                    "",
                ),
            ],
            Coco2017(CocoSplit::Train) => vec![
                Resource::archive(
                    "https://images.cocodataset.org/zips/train2017.zip",
                    "train2017.zip",
                    "",
                    "",
                ),
                Resource::archive(
                    "https://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                    "annotations_trainval2017.zip",
                    "",
                    "",
                ),
            ],
            Coco2017(CocoSplit::Val) => vec![
                Resource::archive(
                    "https://images.cocodataset.org/zips/val2017.zip",
                    "val2017.zip",
                    "",
                    "",
                ),
                Resource::archive(
                    "https://images.cocodataset.org/annotations/annotations_trainval2017.zip",
                    "annotations_trainval2017.zip",
                    "",
                    "",
                ),
            ],
            Voc(VocRelease::Year2012) => vec![Resource::archive(
                "https://thor.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar",
                "VOCtrainval_11-May-2012.tar",
                "6cd6e144f989b92b3379bac3b3de84fd",
                "",
            )],
            Voc(VocRelease::Year2011) => vec![Resource::archive(
                "https://thor.robots.ox.ac.uk/pascal/VOC/voc2011/VOCtrainval_25-May-2011.tar",
                "VOCtrainval_25-May-2011.tar",
                "6c3384ef61512963050cb5d687e5bf1e",
                "",
            )],
            Voc(VocRelease::Year2010) => vec![Resource::archive(
                "https://thor.robots.ox.ac.uk/pascal/VOC/voc2010/VOCtrainval_03-May-2010.tar",
                "VOCtrainval_03-May-2010.tar",
                "da459979d0c395079b5c75ee67908abb",
                "",
            )],
            Voc(VocRelease::Year2009) => vec![Resource::archive(
                "https://thor.robots.ox.ac.uk/pascal/VOC/voc2009/VOCtrainval_11-May-2009.tar",
                "VOCtrainval_11-May-2009.tar",
                "a3e00b113cfcfebf17e343f59da3caa1",
                "",
            )],
            Voc(VocRelease::Year2008) => vec![Resource::archive(
                "https://thor.robots.ox.ac.uk/pascal/VOC/voc2008/VOCtrainval_14-Jul-2008.tar",
                "VOCtrainval_14-Jul-2008.tar",
                "2629fa636546599198acfcfbfcf1904a",
                "",
            )],
            Voc(VocRelease::Year2007) => vec![Resource::archive(
                "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar",
                "VOCtrainval_06-Nov-2007.tar",
                "c52e279531787c972589f7e41ab4ae64",
                "",
            )],
            Voc(VocRelease::Test2007) => vec![Resource::archive(
                "https://thor.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtest_06-Nov-2007.tar",
                "VOCtest_06-Nov-2007.tar",
                "b6e924de25625d8de591ea690078ad9f",
                "",
            )],
            Places365 { split: Places365Split::TrainStandard, small: true } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar",
                    "filelist_places365-standard.tar",
                    "35a0585fee1fa656440f3ab298f8479c",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/train_256_places365standard.tar",
                    "train_256_places365standard.tar",
                    "53ca1c756c3d1e7809517cc47c5561c5",
                    "",
                ),
            ],
            Places365 { split: Places365Split::TrainStandard, small: false } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar",
                    "filelist_places365-standard.tar",
                    "35a0585fee1fa656440f3ab298f8479c",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/train_large_places365standard.tar",
                    "train_large_places365standard.tar",
                    "67e186b496a84c929568076ed01a8aa1",
                    "",
                ),
            ],
            Places365 { split: Places365Split::TrainChallenge, small: true } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-challenge.tar",
                    "filelist_places365-challenge.tar",
                    "70a8307e459c3de41690a7c76c931734",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/train_256_places365challenge.tar",
                    "train_256_places365challenge.tar",
                    "741915038a5e3471ec7332404dfb64ef",
                    "",
                ),
            ],
            Places365 { split: Places365Split::TrainChallenge, small: false } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-challenge.tar",
                    "filelist_places365-challenge.tar",
                    "70a8307e459c3de41690a7c76c931734",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/train_large_places365challenge.tar",
                    "train_large_places365challenge.tar",
                    "605f18e68e510c82b958664ea134545f",
                    "",
                ),
            ],
            Places365 { split: Places365Split::Val, small: true } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar",
                    "filelist_places365-standard.tar",
                    "35a0585fee1fa656440f3ab298f8479c",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/val_256.tar",
                    "val_256.tar",
                    "e27b17d8d44f4af9a78502beb927f808",
                    "",
                ),
            ],
            Places365 { split: Places365Split::Val, small: false } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar",
                    "filelist_places365-standard.tar",
                    "35a0585fee1fa656440f3ab298f8479c",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/val_large.tar",
                    "val_large.tar",
                    "9b71c4993ad89d2d8bcbdc4aef38042f",
                    "",
                ),
            ],
            Places365 { split: Places365Split::Test, small: true } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar",
                    "filelist_places365-standard.tar",
                    "35a0585fee1fa656440f3ab298f8479c",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/test_256.tar",
                    "test_256.tar",
                    "f532f6ad7b582262a2ec8009075e186b",
                    "",
                ),
            ],
            Places365 { split: Places365Split::Test, small: false } => vec![
                Resource::file(
                    "http://data.csail.mit.edu/places/places365/categories_places365.txt",
                    "categories_places365.txt",
                    "06c963b85866bd0649f97cb43dd16673",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/filelist_places365-standard.tar",
                    "filelist_places365-standard.tar",
                    "35a0585fee1fa656440f3ab298f8479c",
                    "",
                ),
                Resource::archive(
                    "http://data.csail.mit.edu/places/places365/test_large.tar",
                    "test_large.tar",
                    "41a4b6b724b1d2cd862fb3871ed59913",
                    "",
                ),
            ],
            CityscapesFine => vec![
                Resource::archive("", "leftImg8bit_trainvaltest.zip", "", ""),
                Resource::archive("", "gtFine_trainvaltest.zip", "", ""),
            ],
            CityscapesCoarse => vec![
                Resource::archive("", "leftImg8bit_trainvaltest.zip", "", ""),
                Resource::archive("", "leftImg8bit_trainextra.zip", "", ""),
                Resource::archive("", "gtCoarse.zip", "", ""),
            ],
            Pcam(TrainValTest::Train) => vec![
                Resource::archive(
                    "https://zenodo.org/records/2546921/files/camelyonpatch_level_2_split_train_x.h5.gz",
                    "camelyonpatch_level_2_split_train_x.h5.gz",
                    "1571f514728f59376b705fc836ff4b63",
                    "pcam",
                ),
                Resource::archive(
                    "https://zenodo.org/records/2546921/files/camelyonpatch_level_2_split_train_y.h5.gz",
                    "camelyonpatch_level_2_split_train_y.h5.gz",
                    "35c2d7259d906cfc8143347bb8e05be7",
                    "pcam",
                ),
            ],
            Pcam(TrainValTest::Val) => vec![
                Resource::archive(
                    "https://zenodo.org/records/2546921/files/camelyonpatch_level_2_split_valid_x.h5.gz",
                    "camelyonpatch_level_2_split_valid_x.h5.gz",
                    "d5b63470df7cfa627aeec8b9dc0c066e",
                    "pcam",
                ),
                Resource::archive(
                    "https://zenodo.org/records/2546921/files/camelyonpatch_level_2_split_valid_y.h5.gz",
                    "camelyonpatch_level_2_split_valid_y.h5.gz",
                    "2b85f58b927af9964a4c15b8f7e8f179",
                    "pcam",
                ),
            ],
            Pcam(TrainValTest::Test) => vec![
                Resource::archive(
                    "https://zenodo.org/records/2546921/files/camelyonpatch_level_2_split_test_x.h5.gz",
                    "camelyonpatch_level_2_split_test_x.h5.gz",
                    "d8c2d60d490dbd479f8199bdfa0cf6ec",
                    "pcam",
                ),
                Resource::archive(
                    "https://zenodo.org/records/2546921/files/camelyonpatch_level_2_split_test_y.h5.gz",
                    "camelyonpatch_level_2_split_test_y.h5.gz",
                    "60a7035772fbdb7f34eb86d4420cf66a",
                    "pcam",
                ),
            ],
            CelebA => vec![
                Resource::archive(
                    "",
                    "img_align_celeba.zip",
                    "00d2c5bc6d35e252742224ab0c1e8fcb",
                    "celeba",
                ),
                Resource::file(
                    "",
                    "list_attr_celeba.txt",
                    "75e246fa4810816ffd6ee81facbd244c",
                    "celeba",
                ),
                Resource::file(
                    "",
                    "identity_CelebA.txt",
                    "32bd1bd63d3c78cd57e08160ec5ed1e2",
                    "celeba",
                ),
                Resource::file(
                    "",
                    "list_bbox_celeba.txt",
                    "00566efa6fedff7a56946cd1c10f1c16",
                    "celeba",
                ),
                Resource::file(
                    "",
                    "list_landmarks_align_celeba.txt",
                    "cc24ecafdb5b50baae59b03474781f8c",
                    "celeba",
                ),
                Resource::file(
                    "",
                    "list_eval_partition.txt",
                    "d32c9cbf5e040fd4025c592c306e6668",
                    "celeba",
                ),
            ],
            WiderFace(TrainValTest::Train) => vec![
                Resource::archive(
                    "",
                    "WIDER_train.zip",
                    "3fedf70df600953d25982bcd13d91ba2",
                    "widerface",
                ),
                Resource::archive(
                    "http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip",
                    "wider_face_split.zip",
                    "0e3767bcf0e326556d407bf5bff5d27c",
                    "widerface",
                ),
            ],
            WiderFace(TrainValTest::Val) => vec![
                Resource::archive(
                    "",
                    "WIDER_val.zip",
                    "dfa7d7e790efa35df3788964cf0bbaea",
                    "widerface",
                ),
                Resource::archive(
                    "http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip",
                    "wider_face_split.zip",
                    "0e3767bcf0e326556d407bf5bff5d27c",
                    "widerface",
                ),
            ],
            WiderFace(TrainValTest::Test) => vec![
                Resource::archive(
                    "",
                    "WIDER_test.zip",
                    "e5d8f4248ed24c334bbd12f49c29dd40",
                    "widerface",
                ),
                Resource::archive(
                    "http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip",
                    "wider_face_split.zip",
                    "0e3767bcf0e326556d407bf5bff5d27c",
                    "widerface",
                ),
            ],
            Fer2013 => vec![Resource::archive("", "fer2013.tar.gz", "", "fer2013")],
            SbuAnnotations => vec![Resource::archive(
                "https://www.cs.rice.edu/~vo9/sbucaptions/SBUCaptionedPhotoDataset.tar.gz",
                "SBUCaptionedPhotoDataset.tar.gz",
                "9aec147b3488753cf758b4d493422285",
                "",
            )],
            Lfw(alignment) => lfw_resources(alignment),
            PhotoTour(release) => vec![photo_tour_resource(release)],
            Flickr8k => vec![
                Resource::archive("", "Flickr8k_Dataset.zip", "", ""),
                Resource::archive("", "Flickr8k_text.zip", "", ""),
            ],
            Flickr30k => vec![
                Resource::archive("", "flickr30k-images.tar.gz", "", ""),
                Resource::file("", "results_20130124.token", "", ""),
            ],
            StanfordCars => vec![
                Resource::archive("", "cars_train.tgz", "", "stanford_cars"),
                Resource::archive("", "cars_test.tgz", "", "stanford_cars"),
                Resource::archive("", "car_devkit.tgz", "", "stanford_cars"),
                Resource::file("", "cars_test_annos_withlabels.mat", "", "stanford_cars"),
            ],
        }
    }
}

const SBD: Resource = Resource::archive(
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/semantic_contours/benchmark.tgz",
    "benchmark.tgz",
    "82b4d87ceb2ed10f6038a1cba92111cb",
    "",
);

fn lfw_resources(alignment: LfwAlignment) -> Vec<Resource> {
    let (image_archive, checksum) = match alignment {
        LfwAlignment::Original => ("lfw.tgz", "a17d05bd522c52d84eca14327a23d494"),
        LfwAlignment::Funneled => ("lfw-funneled.tgz", "1b42dfed7d15c9b2dd63d5e5840c86ad"),
        LfwAlignment::DeepFunneled => ("lfw-deepfunneled.tgz", "68331da3eb755a505a502b5aacb3c201"),
    };
    // The historical UMass download server is no longer usable.
    vec![
        Resource::archive("", image_archive, checksum, "lfw-py"),
        Resource::file("", "pairs.txt", "9f1ba174e4e1c508ff7cdf10ac338a7d", "lfw-py"),
        Resource::file("", "pairsDevTest.txt", "5132f7440eb68cf58910c8a45a2ac10b", "lfw-py"),
        Resource::file("", "pairsDevTrain.txt", "4f27cbf15b2da4a85c1907eb4181ad21", "lfw-py"),
        Resource::file("", "people.txt", "450f0863dd89e85e73936a6d71a3474b", "lfw-py"),
        Resource::file("", "peopleDevTest.txt", "e4bf5be0a43b5dcd9dc5ccfcb8fb19c5", "lfw-py"),
        Resource::file("", "peopleDevTrain.txt", "54eaac34beb6d042ed3a7d883e247a21", "lfw-py"),
        Resource::file("", "lfw-names.txt", "a6d0a479bd074669f656265a6e693f6d", "lfw-py"),
    ]
}

fn photo_tour_resource(release: PhotoTourRelease) -> Resource {
    let (url, archive, checksum, directory) = match release {
        PhotoTourRelease::NotredameHarris => (
            "http://matthewalunbrown.com/patchdata/notredame_harris.zip",
            "notredame_harris.zip",
            "69f8c90f78e171349abdf0307afefe4d",
            "notredame_harris",
        ),
        PhotoTourRelease::YosemiteHarris => (
            "http://matthewalunbrown.com/patchdata/yosemite_harris.zip",
            "yosemite_harris.zip",
            "a73253d1c6fbd3ba2613c45065c00d46",
            "yosemite_harris",
        ),
        PhotoTourRelease::LibertyHarris => (
            "http://matthewalunbrown.com/patchdata/liberty_harris.zip",
            "liberty_harris.zip",
            "c731fcfb3abb4091110d0ae8c7ba182c",
            "liberty_harris",
        ),
        PhotoTourRelease::Notredame => (
            "http://icvl.ee.ic.ac.uk/vbalnt/notredame.zip",
            "notredame.zip",
            "509eda8535847b8c0a90bbb210c83484",
            "notredame",
        ),
        PhotoTourRelease::Yosemite => (
            "http://icvl.ee.ic.ac.uk/vbalnt/yosemite.zip",
            "yosemite.zip",
            "533b2e8eb7ede31be40abc317b2fd4f0",
            "yosemite",
        ),
        PhotoTourRelease::Liberty => (
            "http://icvl.ee.ic.ac.uk/vbalnt/liberty.zip",
            "liberty.zip",
            "fdd9152f138ea5ef2091746689176414",
            "liberty",
        ),
    };
    Resource::archive(url, archive, checksum, directory)
}

#[derive(Clone, Copy)]
enum Layout {
    Archive,
    File,
    Caltech,
    Rename,
}

#[derive(Clone, Copy)]
struct Resource {
    // An empty URL requires a local copy.
    url: &'static str,
    name: &'static str,
    // Some publishers do not provide an archive digest.
    md5: &'static str,
    destination: &'static str,
    layout: Layout,
}

impl Resource {
    const fn archive(
        url: &'static str,
        name: &'static str,
        md5: &'static str,
        destination: &'static str,
    ) -> Self {
        Self { url, name, md5, destination, layout: Layout::Archive }
    }
    const fn file(
        url: &'static str,
        name: &'static str,
        md5: &'static str,
        destination: &'static str,
    ) -> Self {
        Self { url, name, md5, destination, layout: Layout::File }
    }
    const fn caltech(
        url: &'static str,
        name: &'static str,
        md5: &'static str,
        destination: &'static str,
    ) -> Self {
        Self { url, name, md5, destination, layout: Layout::Caltech }
    }
    const fn rename(
        url: &'static str,
        name: &'static str,
        md5: &'static str,
        destination: &'static str,
    ) -> Self {
        Self { url, name, md5, destination, layout: Layout::Rename }
    }

    fn install(self, root: &Path, source: &Path) -> Result<()> {
        let destination = root.join(self.destination);
        match self.layout {
            Layout::Archive => resources::extract_archive(source, destination),
            Layout::File => {
                let destination = destination.join(self.name);
                if source != destination {
                    resources::write_output(&mut File::open(source)?, &destination)?;
                }
                Ok(())
            }
            Layout::Caltech => {
                fs::create_dir_all(root)?;
                let staging = tempfile::tempdir_in(root)?;
                resources::extract_archive(source, staging.path())?;
                for name in ["101_ObjectCategories.tar.gz", "Annotations.tar"] {
                    resources::extract_archive(
                        staging.path().join("caltech-101").join(name),
                        &destination,
                    )?;
                }
                Ok(())
            }
            Layout::Rename => {
                if destination.is_dir() {
                    return Ok(());
                }
                fs::create_dir_all(root)?;
                let staging = tempfile::tempdir_in(root)?;
                resources::extract_archive(source, staging.path())?;
                let extracted = self.name.strip_suffix(".tar.gz").ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("expected a .tar.gz archive, got {}", self.name),
                    )
                })?;
                match fs::rename(staging.path().join(extracted), &destination) {
                    Ok(()) => Ok(()),
                    Err(_) if destination.is_dir() => Ok(()),
                    Err(error) => Err(error.into()),
                }
            }
        }
    }
}
