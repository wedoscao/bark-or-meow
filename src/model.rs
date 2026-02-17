use anyhow::Result;
use candle_core::{D, Tensor};
use candle_nn::{Func, Linear, Module, VarBuilder, ops};
use candle_transformers::models::resnet;

pub struct BarkMeow<'a> {
    base_model: Func<'a>,
    classifier_head: Linear,
}

impl<'a> BarkMeow<'a> {
    pub fn new(pretrained_vb: VarBuilder<'a>, trainable_vb: VarBuilder<'a>) -> Result<Self> {
        let base_model = resnet::resnet18_no_final_layer(pretrained_vb)?;
        let classifier_head = candle_nn::linear(512, 2, trainable_vb.pp("head"))?;

        Ok(Self {
            base_model,
            classifier_head,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let features = self.base_model.forward(x)?;
        let features = features.flatten_from(1)?;
        let logits = self.classifier_head.forward(&features)?;
        Ok(logits)
    }

    pub fn predict(&self, x: &Tensor) -> Result<Tensor> {
        let logits = self.forward(x)?;
        let probabilities = ops::softmax(&logits, D::Minus1)?;
        Ok(probabilities)
    }
}
