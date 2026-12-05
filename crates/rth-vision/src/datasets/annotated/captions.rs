use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use rth::Result;

use super::{ImageTargets, checked_path, entries, has_extension, invalid};

type Captions = ImageTargets<Vec<String>>;

/// Opens Flickr30k or the Flickr8k token file (`filename#n<TAB>caption`).
pub fn flickr_tokens(
    root: impl AsRef<Path>,
    annotation_file: impl AsRef<Path>,
) -> Result<Captions> {
    let root = root.as_ref();
    let annotations = fs::read_to_string(annotation_file)?;
    let mut grouped = BTreeMap::new();
    for line in annotations.lines().filter(|line| !line.trim().is_empty()) {
        let (id, caption) =
            line.split_once('\t').ok_or_else(|| invalid("missing Flickr caption separator"))?;
        let (file, index) =
            id.rsplit_once('#').ok_or_else(|| invalid("missing Flickr caption index"))?;
        if index.parse::<usize>().is_err() {
            return Err(invalid(format!("invalid Flickr caption index {index}")));
        }
        grouped
            .entry(checked_path(root, file)?)
            .or_insert_with(Vec::new)
            .push(caption.trim().to_owned());
    }
    Ok(ImageTargets::labels(grouped.into_iter().collect()))
}

pub fn flickr30k(root: impl AsRef<Path>, annotation_file: impl AsRef<Path>) -> Result<Captions> {
    flickr_tokens(root, annotation_file)
}

/// Opens the Flickr8k `ExpertAnnotations.html` table.
pub fn flickr8k(root: impl AsRef<Path>, annotation_file: impl AsRef<Path>) -> Result<Captions> {
    let source = fs::read_to_string(annotation_file)?;
    let root = root.as_ref();
    let mut indexed = HashMap::new();
    for path in entries(root)?.into_iter().filter(|path| has_extension(path, "jpg")) {
        if let Some((id, _)) =
            path.file_stem().and_then(|stem| stem.to_str()).and_then(|stem| stem.split_once('_'))
        {
            indexed.entry(id.to_owned()).or_insert(path);
        }
    }
    let mut table_depth = 0usize;
    let mut current = None;
    let mut active = None;
    let mut text = String::new();
    let mut grouped = BTreeMap::new();
    let mut source = source.as_str();
    while let Some((preceding, after)) = source.split_once('<') {
        if active.is_some() {
            text.push_str(preceding);
        } else if preceding.trim() == "Image Not Found" {
            current = None;
        }
        if let Some(comment) = after.strip_prefix("!--") {
            source = comment
                .split_once("-->")
                .ok_or_else(|| invalid("unterminated Flickr8k HTML comment"))?
                .1;
            continue;
        }
        let (tag, tail) =
            after.split_once('>').ok_or_else(|| invalid("unterminated Flickr8k HTML tag"))?;
        source = tail;
        let tag = tag.split_ascii_whitespace().next().unwrap_or_default().to_ascii_lowercase();
        match tag.as_str() {
            "table" => table_depth += 1,
            "/table" => {
                table_depth = table_depth.saturating_sub(1);
                current = None;
            }
            "a" | "li" if table_depth != 0 => {
                active = Some(if tag == "a" { "a" } else { "li" });
                text.clear();
            }
            "/a" if active == Some("a") => {
                let url = text.trim().trim_end_matches('/');
                current = url.rsplit('/').next().and_then(|id| indexed.get(id)).cloned();
                if let Some(path) = &current {
                    grouped.entry(path.clone()).or_insert_with(Vec::new);
                }
                active = None;
            }
            "/li" if active == Some("li") => {
                if let Some(path) = &current {
                    let caption = quick_xml::escape::unescape(text.trim()).map_err(|error| {
                        invalid(format!("invalid Flickr8k caption escape: {error}"))
                    })?;
                    grouped.entry(path.clone()).or_insert_with(Vec::new).push(caption.into_owned());
                }
                active = None;
            }
            _ => {}
        }
    }
    if grouped.is_empty() {
        return Err(invalid("no image captions found in Flickr8k annotation table"));
    }
    Ok(ImageTargets::labels(grouped.into_iter().collect()))
}

/// Reads SBU captions for photos already present in the extracted dataset.
pub fn sbu(root: impl AsRef<Path>) -> Result<ImageTargets<String>> {
    let root = root.as_ref().join("dataset");
    let urls = fs::read_to_string(root.join("SBU_captioned_photo_dataset_urls.txt"))?;
    let captions = fs::read_to_string(root.join("SBU_captioned_photo_dataset_captions.txt"))?;
    if urls.lines().count() != captions.lines().count() {
        return Err(invalid("SBU URL and caption files have different lengths"));
    }
    let mut samples = Vec::new();
    for (url, caption) in urls.lines().zip(captions.lines()) {
        let name =
            url.trim().rsplit('/').next().ok_or_else(|| invalid("missing SBU photo filename"))?;
        let path = checked_path(&root, name)?;
        if path.is_file() {
            samples.push((path, caption.trim_end().to_owned()));
        }
    }
    Ok(ImageTargets::labels(samples))
}

/// Opens the rendered-sst2 classification dataset, using negative=0 and positive=1.
pub fn rendered_sst2(root: impl AsRef<Path>, split: &str) -> Result<ImageTargets<i64>> {
    let folder = match split {
        "train" => "train",
        "val" => "valid",
        "test" => "test",
        _ => return Err(invalid(format!("unknown RenderedSST2 split {split}"))),
    };
    let root = root.as_ref().join("rendered-sst2").join(folder);
    let mut samples = Vec::new();
    for (label, name) in [(0, "negative"), (1, "positive")] {
        let first = samples.len();
        collect_png(&root.join(name), label, &mut samples)?;
        if samples.len() == first {
            return Err(invalid(format!("no PNG samples found in {}", root.join(name).display())));
        }
    }
    Ok(ImageTargets::labels(samples))
}

fn collect_png(dir: &Path, label: i64, samples: &mut Vec<(PathBuf, i64)>) -> Result<()> {
    for entry in entries(dir)? {
        if entry.symlink_metadata()?.is_dir() {
            collect_png(&entry, label, samples)?;
        } else if entry.is_file() && has_extension(&entry, "png") {
            samples.push((entry, label));
        }
    }
    Ok(())
}
