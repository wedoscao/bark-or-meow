use anyhow::Result;
use bark_or_meow::{
    config::Config,
    data::{get_features_batch, get_target_batch, read_parquet},
    model::BarkMeow,
};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;

fn main() -> Result<()> {
    println!("Reading config...");
    let config = Config::new("config/config.json")?;

    println!("Initializing devices...");
    let cpu = Device::Cpu;
    let cuda = Device::new_cuda(0)?;

    println!("Loading evaluation dataset...");
    let df = read_parquet("data/test.parquet".into())?;
    let features_batch = get_features_batch(&df, &cpu)?;
    let target_batch = get_target_batch(&df, &cpu)?;

    println!("Loading models...");
    let pretrained_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(
            &["models/resnet18.safetensors"],
            candle_core::DType::F32,
            &cuda,
        )?
    };
    let best_model_path = "models/model.safetensors";
    let trained_vb = unsafe {
        VarBuilder::from_mmaped_safetensors(&[best_model_path], candle_core::DType::F32, &cuda)?
    };
    let model = BarkMeow::new(pretrained_vb, trained_vb)?;

    println!("Evaluating...");

    let indices: Vec<usize> = (0..df.height()).collect();

    let mut total_loss = 0.0;
    let mut num_batches = 0;

    let mut tp = 0.0;
    let mut fp = 0.0;
    let mut tn = 0.0;
    let mut fn_count = 0.0;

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
        let loss = candle_nn::loss::cross_entropy(&logits, &batch_targets)?;
        total_loss += loss.to_scalar::<f32>()?;

        let predictions = logits.argmax(candle_core::D::Minus1)?;

        let preds_vec = predictions.to_vec1::<u32>()?;
        let targets_vec = batch_targets.to_vec1::<u32>()?;

        for (pred, target) in preds_vec.iter().zip(targets_vec.iter()) {
            match (pred, target) {
                (1, 1) => tp += 1.0,
                (1, 0) => fp += 1.0,
                (0, 0) => tn += 1.0,
                (0, 1) => fn_count += 1.0,
                _ => unreachable!(),
            }
        }

        num_batches += 1;
    }

    let avg_loss = total_loss / num_batches as f32;

    let accuracy = (tp + tn) / (tp + tn + fp + fn_count);

    let precision = if (tp + fp) > 0.0 { tp / (tp + fp) } else { 0.0 };

    let recall = if (tp + fn_count) > 0.0 {
        tp / (tp + fn_count)
    } else {
        0.0
    };

    let f1_score = if (precision + recall) > 0.0 {
        2.0 * (precision * recall) / (precision + recall)
    } else {
        0.0
    };

    println!("\n=== Evaluation Results ===");
    println!("Average Loss: {:.4}", avg_loss);
    println!("Accuracy:     {:.2}%", accuracy * 100.0);
    println!("Precision:    {:.4}", precision);
    println!("Recall:       {:.4}", recall);
    println!("F1-Score:     {:.4}", f1_score);
    println!("--------------------------");
    println!("Confusion Matrix:");
    println!("True Positives (Dog as Dog): {}", tp);
    println!("False Positives (Cat as Dog): {}", fp);
    println!("True Negatives (Cat as Cat): {}", tn);
    println!("False Negatives (Dog as Cat): {}", fn_count);

    Ok(())
}
