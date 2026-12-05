use std::fs;
use std::path::Path;

use flate2::{Compression, write::ZlibEncoder};
use rth::{Kind, Result};
use rth_vision::datasets::{annotated::*, data::Dataset};

fn file(root: &Path, relative: &str, contents: impl AsRef<[u8]>) {
    let path = root.join(relative);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

fn image(root: &Path, name: &str) {
    let path = root.join(name);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    image::RgbImage::from_pixel(2, 2, image::Rgb([5, 10, 15])).save(path).unwrap();
}

#[test]
fn coco_sorts_image_ids_and_preserves_empty_targets() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(root, "jpeg/a.jpg");
    image(root, "jpeg/b.jpg");
    file(
        root,
        "instances.json",
        r#"{
        "images": [{"id":20,"file_name":"b.jpg"},{"id":10,"file_name":"a.jpg"}],
        "annotations":[{"id":7,"image_id":20,"category_id":6,"bbox":[0,1,1,2],"area":2,
                        "iscrowd":1,"segmentation":{"size":[2,2],"counts":[0,2,2]}}]
    }"#,
    );
    let data = coco_detection(root.join("jpeg"), root.join("instances.json"))?;
    assert_eq!(data.len(), 2);
    assert!(data.get(0)?.1.is_empty());
    let (decoded, targets) = data.get(1)?;
    assert_eq!(decoded.size(), [3, 2, 2]);
    assert_eq!(targets[0].category_id, 6);
    assert_eq!(targets[0].bbox, [0., 1., 1., 2.]);
    assert!(targets[0].segmentation.as_ref().unwrap().is_object());
    file(
        root,
        "captions.json",
        r#"{
        "images":[{"id":20,"file_name":"b.jpg"}],
        "annotations":[{"image_id":20,"id":2,"caption":"night"},{"image_id":20,"id":3,"caption":"day"}]
    }"#,
    );
    let captions = coco_captions(root.join("jpeg"), root.join("captions.json"))?;
    assert_eq!(captions.get(0)?.1, ["night", "day"]);
    Ok(())
}

#[test]
fn voc_2011_reads_xml_and_raw_palette_indices() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("TrainVal/VOCdevkit/VOC2011");
    image(&root, "JPEGImages/item.jpg");
    file(&root, "ImageSets/Main/train.txt", "item\n");
    file(&root, "ImageSets/Segmentation/train.txt", "item\n");
    file(
        &root,
        "Annotations/item.xml",
        r#"
        <annotation>
          <filename>item.jpg</filename>
          <size><width>2</width><height>2</height><depth>3</depth></size>
          <object><name>person</name><difficult>1</difficult>
             <bndbox><xmin>1</xmin><ymin>0</ymin><xmax>2</xmax><ymax>2</ymax></bndbox>
             <part><name>head</name><bndbox><xmin>1</xmin><ymin>0</ymin><xmax>2</xmax><ymax>1</ymax></bndbox></part>
          </object>
          <object><name>dog</name>
             <bndbox><xmin>0</xmin><ymin>0</ymin><xmax>1</xmax><ymax>1</ymax></bndbox>
          </object>
        </annotation>"#,
    );
    let ann = voc_detection(dir.path(), 2011, "train")?.get(0)?.1;
    assert_eq!(ann.size.width, 2);
    assert_eq!(ann.objects.len(), 2);
    assert_eq!(ann.objects[0].part[0].name, "head");

    let target = root.join("SegmentationClass/item.png");
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    let mut encoder = png::Encoder::new(fs::File::create(target).unwrap(), 2, 2);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_palette(vec![123; 768]);
    encoder.write_header().unwrap().write_image_data(&[0, 5, 255, 8]).unwrap();
    let mask = voc_segmentation(dir.path(), 2011, "train")?.get(0)?.1;
    assert_eq!(Vec::<Vec<i64>>::try_from(&mask)?, vec![vec![0, 5], vec![255, 8]]);
    Ok(())
}

#[test]
fn cityscapes_preserves_sixteen_bit_instance_ids() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(root, "leftImg8bit/train/city/sample_leftImg8bit.png");
    let target = root.join("gtFine/train/city/sample_gtFine_instanceIds.png");
    fs::create_dir_all(target.parent().unwrap()).unwrap();
    let mut encoder = png::Encoder::new(fs::File::create(target).unwrap(), 2, 2);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Sixteen);
    encoder
        .write_header()
        .unwrap()
        .write_image_data(&[0, 0, 0x04, 0x00, 0x17, 0x70, 0, 1])
        .unwrap();
    file(root, "gtFine/train/city/sample_gtFine_polygons.json", r#"{"objects":[]}"#);
    let data = cityscapes(
        root,
        "train",
        CityscapesMode::Fine,
        &[CityscapesTargetType::Instance, CityscapesTargetType::Polygon],
    )?;
    let (_, targets) = data.get(0)?;
    let CityscapesTarget::Instance(mask) = &targets[0] else { panic!("expected instance mask") };
    assert_eq!(Vec::<Vec<i64>>::try_from(mask)?, vec![vec![0, 1024], vec![6000, 1]]);
    assert!(matches!(&targets[1], CityscapesTarget::Polygon(value) if value["objects"].is_array()));
    Ok(())
}

#[test]
fn widerface_empty_rows_and_attribute_order() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(root, "WIDER_train/images/a.jpg");
    image(root, "WIDER_train/images/b.jpg");
    file(
        root,
        "wider_face_split/wider_face_train_bbx_gt.txt",
        "a.jpg\n0\n0 0 0 0 0 0 0 0 0 0\nb.jpg\n1\n1 2 3 4 0 1 0 1 2 0\n",
    );
    let dataset = wider_face(root, "train")?;
    assert!(dataset.get(0)?.1.unwrap().is_empty());
    let pair = dataset.get(1)?.1.unwrap();
    assert_eq!(pair[0].bbox, [1, 2, 3, 4]);
    assert_eq!(pair[0].occlusion, 2);
    assert_eq!(pair[0].invalid, 1);
    Ok(())
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn mat_element(kind: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = words(&[kind, payload.len() as u32]);
    out.extend(payload);
    if kind != 15 {
        out.resize(out.len().next_multiple_of(8), 0);
    }
    out
}

fn matrix(class: u32, dims: &[u32], name: &[u8], children: Vec<u8>) -> Vec<u8> {
    let mut payload = mat_element(6, &words(&[class, 0]));
    payload.extend(mat_element(5, &words(dims)));
    payload.extend(mat_element(1, name));
    payload.extend(children);
    mat_element(14, &payload)
}

#[test]
fn sbd_reads_compressed_struct_and_sparse_boundaries() -> Result<()> {
    use std::io::Write;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(root, "img/test.jpg");
    file(root, "train.txt", "test\n");
    let mut fields = mat_element(5, &words(&[16]));
    fields.extend(mat_element(1, b"Segmentation\0\0\0\0Boundaries\0\0\0\0\0\0"));
    fields.extend(matrix(9, &[2, 3], b"", mat_element(2, &[1, 4, 2, 5, 3, 6])));
    let rows = mat_element(5, &words(&[1, 0]));
    let pointers = mat_element(5, &words(&[0, 1, 1, 2]));
    let values = mat_element(2, &[1, 1]);
    let plane = matrix(5, &[2, 3], b"", [rows, pointers, values].concat());
    fields.extend(matrix(1, &[20, 1], b"", plane.repeat(20)));
    let payload = matrix(2, &[1, 1], b"GTcls", fields);
    let mut compressor = ZlibEncoder::new(Vec::new(), Compression::default());
    compressor.write_all(&payload).unwrap();
    let mut file_bytes = vec![0u8; 126];
    file_bytes.extend(b"IM");
    file_bytes.extend(mat_element(15, &compressor.finish().unwrap()));
    file(root, "cls/test.mat", file_bytes);
    let (_, labels) = sbd_segmentation(root, "train")?.get(0)?;
    assert_eq!(Vec::<Vec<u8>>::try_from(&labels)?, vec![vec![1, 2, 3], vec![4, 5, 6]]);
    let (_, boundaries) = sbd_boundaries(root, "train")?.get(0)?;
    assert_eq!(boundaries.size(), [20, 2, 3]);
    assert_eq!(boundaries.kind(), Kind::Uint8);
    assert_eq!(Vec::<Vec<u8>>::try_from(&boundaries.get(0))?, vec![vec![0, 0, 1], vec![1, 0, 0]]);
    Ok(())
}

#[test]
fn face_metadata_pairs_labels_by_filename_and_identity() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(root, "celeba/img_align_celeba/a.jpg");
    image(root, "celeba/img_align_celeba/b.jpg");
    file(root, "celeba/list_eval_partition.txt", "a.jpg 0\nb.jpg 1\n");
    file(root, "celeba/list_attr_celeba.txt", "2\nSmile Glasses\nb.jpg -1 -1\na.jpg 1 -1\n");
    file(root, "celeba/identity_CelebA.txt", "b.jpg 7\na.jpg 9\n");
    let faces = celeba(root, "train", &[CelebATargetType::Identity, CelebATargetType::Attributes])?;
    assert_eq!(faces.attributes, ["Smile", "Glasses"]);
    assert_eq!(faces.len(), 1);
    assert_eq!(
        faces.get(0)?.1,
        [CelebATarget::Identity(9), CelebATarget::Attributes(vec![true, false])]
    );

    image(root, "lfw-py/lfw_funneled/PersonA/PersonA_0001.jpg");
    image(root, "lfw-py/lfw_funneled/PersonA/PersonA_0002.jpg");
    image(root, "lfw-py/lfw_funneled/PersonB/PersonB_0001.jpg");
    file(root, "lfw-py/lfw-names.txt", "PersonA 2\nPersonB 1\n");
    file(root, "lfw-py/peopleDevTrain.txt", "2\nPersonB\t1\nPersonA\t2\n");
    file(root, "lfw-py/pairsDevTest.txt", "1\nPersonA\t1\t2\nPersonA\t1\tPersonB\t1\n");
    assert_eq!(lfw_people(root, "train", LfwAlignment::Funneled)?.get(0)?.1, 1);
    let pairs = lfw_pairs(root, "test", LfwAlignment::Funneled)?;
    assert!(pairs.get(0)?.2);
    assert!(!pairs.get(1)?.2);
    Ok(())
}

#[test]
fn caption_sources_preserve_annotation_order() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(root, "pictures/123_name.jpg");
    file(
        root,
        "annotations.html",
        "<table><tr><td><a href='#'>https://flickr.invalid/photos/a/123/</a></td><td><li>red &amp; blue</li><li>some birds</li></td></tr></table>",
    );
    file(
        root,
        "annotations.tokens",
        "123_name.jpg#0\tfirst caption\n123_name.jpg#1\tsecond caption\n",
    );
    assert_eq!(
        flickr8k(root.join("pictures"), root.join("annotations.html"))?.get(0)?.1,
        ["red & blue", "some birds"]
    );
    assert_eq!(
        flickr30k(root.join("pictures"), root.join("annotations.tokens"))?.get(0)?.1,
        ["first caption", "second caption"]
    );
    image(root, "dataset/exists.jpg");
    file(
        root,
        "dataset/SBU_captioned_photo_dataset_urls.txt",
        "https://photos.invalid/gone.jpg\nhttps://photos.invalid/exists.jpg\n",
    );
    file(
        root,
        "dataset/SBU_captioned_photo_dataset_captions.txt",
        "missing image\nexisting image\n",
    );
    let sbu = sbu(root)?;
    assert_eq!(sbu.len(), 1);
    assert_eq!(sbu.get(0)?.1, "existing image");
    Ok(())
}

#[test]
fn kitti_phototour_and_sst2_expose_task_targets() -> Result<()> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    image(root, "Kitti/raw/training/image_2/000001.png");
    file(
        root,
        "Kitti/raw/training/label_2/000001.txt",
        "Car 0.5 2 -0.1 0 0 2 2 1.5 1.4 3.3 -1.5 0 6.2 0.4\n",
    );
    let target = kitti(root, true)?.get(0)?.1.unwrap();
    assert_eq!(target[0].class, "Car");
    assert_eq!(target[0].location, [-1.5, 0., 6.2]);

    image(root, "rendered-sst2/valid/negative/n.png");
    image(root, "rendered-sst2/valid/positive/p.png");
    let data = rendered_sst2(root, "val")?;
    assert_eq!(data.get(0)?.1, 0);
    assert_eq!(data.get(1)?.1, 1);

    file(root, "liberty/info.txt", "4 1\n5 2\n");
    file(root, "liberty/m50_100000_100000_0.txt", "0 4 0 1 5 0\n");
    image::GrayImage::from_fn(128, 64, |x, _| image::Luma([if x < 64 { 7 } else { 9 }]))
        .save(root.join("liberty/patches.bmp"))
        .unwrap();
    let photo = PhotoTour::new(root, "liberty", false)?;
    let PhotoTourSample::Pair { first, second, matches } = photo.get(0)? else {
        panic!("expected PhotoTour pair")
    };
    assert_eq!(first.size(), [64, 64]);
    assert_eq!(first.int64_value(&[0, 0]), 7);
    assert_eq!(second.int64_value(&[0, 0]), 9);
    assert!(!matches);
    Ok(())
}
