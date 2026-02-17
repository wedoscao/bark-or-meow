use std::{
    io::{self, Write},
    path::Path,
};

use anyhow::{Result, bail};
use bark_or_meow::{data::load_image, model::BarkMeow, utils::read_image};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

fn main() -> Result<()> {
    let mut path = String::new();

    print!("Path of image: ");
    io::stdout().flush()?;
    io::stdin().read_line(&mut path)?;

    let path = path.trim();
    let path = shellexpand::tilde(path).to_string();
    let path = Path::new(&path);
    if !path.is_file() {
        bail!("{} is not a file", path.to_string_lossy());
    }

    let device = Device::cuda_if_available(0)?;

    let image = read_image(path)?;
    let features = load_image(&image, &device)?;

    let pretrained_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&["models/resnet18.safetensors"], DType::F32, &device)?
    };
    let trainable_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&["models/model.safetensors"], DType::F32, &device)?
    };
    let model = BarkMeow::new(pretrained_vb, trainable_vb)?;

    let probabilities = model.predict(&features)?;
    let probs_vec = probabilities.flatten_all()?.to_vec1::<f32>()?;
    let cat_prob = probs_vec[0] * 100.0;
    let dog_prob = probs_vec[1] * 100.0;

    println!("=== Prediction Results ===");
    println!("Image: {}", path.to_string_lossy());
    println!("Cat: {:.2}%", cat_prob);
    println!("Dog: {:.2}%", dog_prob);

    if dog_prob > cat_prob {
        println!("Verdict: It's a Dog!");
    } else {
        println!("Verdict: It's a Cat!");
    }

    Ok(())
}
