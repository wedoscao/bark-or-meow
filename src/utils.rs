use std::path::Path;

use anyhow::Result;
use image::{DynamicImage, imageops::FilterType};

pub fn read_image<P>(path: P) -> Result<DynamicImage>
where
    P: AsRef<Path>,
{
    let image = image::open(path)?;
    let image = image.resize_exact(224, 224, FilterType::Triangle);
    Ok(image)
}
