use std::f32;

use anyhow::Result;
use bark_or_meow::{
    config::Config,
    data::{get_features_batch, get_target_batch, read_parquet},
    model::BarkMeow,
};
use candle_core::{Device, Tensor};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap, loss};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

fn main() -> Result<()> {
    println!("Reading config...");
    let config = Config::new("config/config.json")?;

    println!("Initializing devices...");
    let cpu = Device::Cpu;
    let cuda = Device::new_cuda(0)?;

    println!("Loading dataset...");
    let df = read_parquet("data/train.parquet".into())?;
    let features_batch = get_features_batch(&df, &cpu)?;
    let target_batch = get_target_batch(&df, &cpu)?;

    println!("Initializing model...");
    let pretrained_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &["models/resnet18.safetensors"],
            candle_core::DType::F32,
            &cuda,
        )?
    };
    let vm = VarMap::new();
    let trainable_vb = VarBuilder::from_varmap(&vm, candle_core::DType::F32, &cuda);
    let model = BarkMeow::new(pretrained_vb, trainable_vb)?;

    println!("Seed: {:?}", config.seed);
    println!("Epochs: {}", config.epochs);
    println!("Batch size: {}", config.batch_size);
    println!("Patience: {}", config.patience);
    println!("Min improvement: {}\n", config.min_improvement);

    let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
    let mut indices: Vec<usize> = (0..df.height()).collect();

    let params = ParamsAdamW {
        lr: config.learning_rate,
        ..Default::default()
    };
    let mut optimizer = AdamW::new(vm.all_vars(), params)?;

    let mut best_loss = f32::INFINITY;
    let mut epochs_without_improvement: usize = 0;

    for epoch in 1..=config.epochs {
        indices.shuffle(&mut rng);

        let mut epoch_loss = 0.0;
        let mut num_batches = 0;

        for chunk in indices.chunks(config.batch_size) {
            let chunk_u32: Vec<u32> = chunk.iter().map(|&x| x as u32).collect();
            let index_tensor = Tensor::new(chunk_u32.as_slice(), &cpu)?;

            let batch_features = features_batch
                .index_select(&index_tensor, 0)?
                .to_device(&cuda)?;
            let batch_targets = target_batch
                .index_select(&index_tensor, 0)?
                .to_device(&cuda)?;

            let logits = model.forward(&batch_features)?;
            let loss = loss::cross_entropy(&logits, &batch_targets)?;

            optimizer.backward_step(&loss)?;

            let batch_loss = loss.to_scalar::<f32>()?;
            epoch_loss += batch_loss;
            num_batches += 1;
        }
        let avg_epoch_loss = epoch_loss / num_batches as f32;
        if avg_epoch_loss < (best_loss - config.min_improvement) {
            best_loss = avg_epoch_loss;
            epochs_without_improvement = 0;
            let path = format!("models/model_{}.safetensors", avg_epoch_loss);
            println!("Found best loss at epoch {}: {}", epoch, best_loss);
            vm.save(path)?
        } else {
            epochs_without_improvement += 1;

            if epochs_without_improvement >= config.patience {
                println!("\nEarly stopping at epoch {}", epoch);
                println!("Best loss: {}", best_loss);
                break;
            }
        }
    }

    Ok(())
}
