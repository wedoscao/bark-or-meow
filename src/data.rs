use anyhow::Result;
use candle_core::{Device, Tensor};
use image::{DynamicImage, imageops::FilterType};
use polars::{
    frame::DataFrame,
    prelude::{LazyFrame, PlRefPath, ScanArgsParquet, col},
};

pub fn read_parquet(path: PlRefPath) -> Result<DataFrame>
where
{
    let lf = LazyFrame::scan_parquet(path, ScanArgsParquet::default())?;
    let df = lf
        .with_columns([col("image")
            .struct_()
            .field_by_name("bytes")
            .alias("raw_bytes")])
        .collect()?;

    Ok(df)
}

pub fn load_image(image: &DynamicImage, device: &Device) -> Result<Tensor> {
    let image = image.resize_exact(224, 224, FilterType::Triangle);
    let rgb_image = image.to_rgb8();
    let (width, height) = rgb_image.dimensions();
    let raw_pixels = rgb_image.into_raw();
    let mut f32_pixels: Vec<f32> = raw_pixels.into_iter().map(|p| p as f32 / 255.0).collect();
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    for i in (0..f32_pixels.len()).step_by(3) {
        f32_pixels[i] = (f32_pixels[i] - mean[0]) / std[0]; // Red
        f32_pixels[i + 1] = (f32_pixels[i + 1] - mean[1]) / std[1]; // Green
        f32_pixels[i + 2] = (f32_pixels[i + 2] - mean[2]) / std[2]; // Blue
    }

    let tensor = Tensor::from_vec(f32_pixels, (height as usize, width as usize, 3), device)?;
    let tensor = tensor.permute((2, 0, 1))?;
    let tensor = tensor.unsqueeze(0)?;
    Ok(tensor)
}

fn from_bytes(img_bytes: &[u8], device: &Device) -> Result<Tensor> {
    let img = image::load_from_memory(img_bytes)?;
    let img = img.resize_exact(224, 224, FilterType::Triangle);
    let rgb_img = img.to_rgb8();
    let (width, height) = rgb_img.dimensions();
    let raw_pixels = rgb_img.into_raw();
    let mut f32_pixels: Vec<f32> = raw_pixels.into_iter().map(|p| p as f32 / 255.0).collect();
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    for i in (0..f32_pixels.len()).step_by(3) {
        f32_pixels[i] = (f32_pixels[i] - mean[0]) / std[0]; // Red
        f32_pixels[i + 1] = (f32_pixels[i + 1] - mean[1]) / std[1]; // Green
        f32_pixels[i + 2] = (f32_pixels[i + 2] - mean[2]) / std[2]; // Blue
    }

    let tensor = Tensor::from_vec(f32_pixels, (height as usize, width as usize, 3), device)?;
    let tensor = tensor.permute((2, 0, 1))?;
    let tensor = tensor.unsqueeze(0)?;
    Ok(tensor)
}

pub fn get_features_batch(df: &DataFrame, device: &Device) -> Result<Tensor> {
    let column = df.column("raw_bytes")?;

    let chunks = column.binary()?;

    let mut features_list: Vec<Tensor> = Vec::new();

    for image in chunks.into_iter() {
        let image = image.unwrap();
        let features = from_bytes(image, device)?;
        features_list.push(features);
    }

    let features_batch = Tensor::cat(&features_list, 0)?;
    Ok(features_batch)
}

pub fn get_target_batch(df: &DataFrame, device: &Device) -> Result<Tensor> {
    let column = df.column("labels")?;
    let chunks = column.i64()?;

    let mut target_list: Vec<u32> = Vec::with_capacity(chunks.len());

    for label in chunks.into_iter() {
        let target = label.unwrap() as u32;
        target_list.push(target);
    }

    let target_batch = Tensor::from_vec(target_list, (chunks.len(),), device)?;
    Ok(target_batch)
}
