use burn::module::Module;
use burn::tensor::{backend::Backend, Tensor};
use burn::nn::{Linear, LinearConfig, Dropout, DropoutConfig, LayerNorm, LayerNormConfig};
use burn::config::Config;

/// Configuration for the embedding model architecture
#[derive(Config, Debug)]
pub struct EmbeddingModelConfig {
    /// Vocabulary size
    pub vocab_size: usize,
    /// Hidden size (embedding dimension)
    pub hidden_size: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Intermediate size in feed-forward layers
    pub intermediate_size: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Dropout probability
    #[config(default = "0.1")]
    pub dropout: f64,
    /// Whether to use mean pooling (vs CLS token)
    #[config(default = "true")]
    pub use_mean_pooling: bool,
}

impl EmbeddingModelConfig {
    /// Create config for All-MiniLM-L6-v2
    pub fn all_minilm_l6_v2() -> Self {
        Self::new(30522, 384, 6, 12, 1536, 512)
    }

    /// Create config for All-MPNet-Base-v2
    pub fn all_mpnet_base_v2() -> Self {
        Self::new(30527, 768, 12, 12, 3072, 514)
    }

    /// Create config for DistilBERT
    pub fn distilbert_base() -> Self {
        Self::new(30522, 768, 6, 12, 3072, 512)
    }
}

/// Simplified embedding model for sentence embeddings
/// This is a basic transformer-based model suitable for fine-tuning
#[derive(Module, Debug)]
pub struct EmbeddingModel<B: Backend> {
    /// Token embeddings
    pub embeddings: Embedding<B>,
    /// Transformer encoder layers
    pub encoder: TransformerEncoder<B>,
    /// Pooling configuration
    pub use_mean_pooling: bool,
}

impl<B: Backend> EmbeddingModel<B> {
    /// Create a new embedding model
    pub fn new(config: &EmbeddingModelConfig, device: &B::Device) -> Self {
        let embeddings = EmbeddingConfig::new(
            config.vocab_size,
            config.hidden_size,
            config.max_seq_len,
        )
        .init(device);

        let encoder = TransformerEncoderConfig::new(
            config.hidden_size,
            config.num_layers,
            config.num_heads,
            config.intermediate_size,
            config.dropout,
        )
        .init(device);

        Self {
            embeddings,
            encoder,
            use_mean_pooling: config.use_mean_pooling,
        }
    }

    /// Forward pass: convert token IDs to embeddings
    /// 
    /// # Arguments
    /// * `input_ids` - Token IDs tensor of shape [batch_size, seq_len]
    /// * `attention_mask` - Attention mask tensor of shape [batch_size, seq_len]
    /// 
    /// # Returns
    /// Sentence embeddings of shape [batch_size, hidden_size]
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2, burn::tensor::Int>,
        attention_mask: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        // Get token embeddings
        let embedded = self.embeddings.forward(input_ids.clone());

        // Pass through encoder
        let encoded = self.encoder.forward(embedded, attention_mask.clone());

        // Pool to get sentence embedding
        if self.use_mean_pooling {
            self.mean_pooling(encoded, attention_mask)
        } else {
            // Use [CLS] token (first token)
            encoded.slice([0..encoded.dims()[0], 0..1, 0..encoded.dims()[2]]).squeeze(1)
        }
    }

    /// Mean pooling over sequence length, weighted by attention mask
    fn mean_pooling(&self, encoded: Tensor<B, 3>, attention_mask: Tensor<B, 2>) -> Tensor<B, 2> {
        // encoded: [batch_size, seq_len, hidden_size]
        // attention_mask: [batch_size, seq_len]

        // Expand attention mask to match encoded dimensions
        let mask_expanded = attention_mask
            .clone()
            .unsqueeze_dim(2); // [batch_size, seq_len, 1]

        // Multiply encoded by mask and sum over sequence
        let masked = encoded * mask_expanded.clone();
        let summed = masked.sum_dim(1); // [batch_size, hidden_size]

        // Divide by number of non-masked tokens
        let counts = mask_expanded.sum_dim(1).clamp_min(1e-9); // [batch_size, 1]
        summed / counts
    }
}

/// Token and positional embeddings
#[derive(Module, Debug)]
pub struct Embedding<B: Backend> {
    token_embedding: Linear<B>,
    position_embedding: Tensor<B, 2>,
    layer_norm: LayerNorm<B>,
    dropout: Dropout,
}

#[derive(Config)]
struct EmbeddingConfig {
    vocab_size: usize,
    hidden_size: usize,
    max_seq_len: usize,
    #[config(default = "0.1")]
    dropout: f64,
}

impl EmbeddingConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> Embedding<B> {
        let token_embedding = LinearConfig::new(self.vocab_size, self.hidden_size)
            .with_bias(true)
            .init(device);

        // Initialize position embeddings
        let position_embedding = Tensor::random(
            [self.max_seq_len, self.hidden_size],
            burn::tensor::Distribution::Normal(0.0, 0.02),
            device,
        );

        let layer_norm = LayerNormConfig::new(self.hidden_size).init(device);
        let dropout = DropoutConfig::new(self.dropout).init();

        Embedding {
            token_embedding,
            position_embedding,
            layer_norm,
            dropout,
        }
    }
}

impl<B: Backend> Embedding<B> {
    fn forward(&self, input_ids: Tensor<B, 2, burn::tensor::Int>) -> Tensor<B, 3> {
        let [batch_size, seq_len] = input_ids.dims();

        // Convert token IDs to embeddings via lookup
        // For simplicity, we'll use a linear layer approach
        // In production, you'd want a proper embedding lookup
        let token_embeds = self.token_embedding.forward(
            input_ids.float().unsqueeze_dim(2)
        ).squeeze(2); // [batch_size, seq_len, hidden_size]

        // Add position embeddings
        let positions = self.position_embedding
            .clone()
            .slice([0..seq_len, 0..self.position_embedding.dims()[1]])
            .unsqueeze_dim(0)
            .repeat_dim(0, batch_size);

        let embeddings = token_embeds + positions;

        // Layer norm and dropout
        let normalized = self.layer_norm.forward(embeddings);
        self.dropout.forward(normalized)
    }
}

/// Transformer encoder with multiple layers
#[derive(Module, Debug)]
pub struct TransformerEncoder<B: Backend> {
    layers: Vec<TransformerLayer<B>>,
}

#[derive(Config)]
struct TransformerEncoderConfig {
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
    intermediate_size: usize,
    dropout: f64,
}

impl TransformerEncoderConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> TransformerEncoder<B> {
        let layers = (0..self.num_layers)
            .map(|_| {
                TransformerLayerConfig::new(
                    self.hidden_size,
                    self.num_heads,
                    self.intermediate_size,
                    self.dropout,
                )
                .init(device)
            })
            .collect();

        TransformerEncoder { layers }
    }
}

impl<B: Backend> TransformerEncoder<B> {
    fn forward(&self, x: Tensor<B, 3>, attention_mask: Tensor<B, 2>) -> Tensor<B, 3> {
        let mut output = x;
        for layer in &self.layers {
            output = layer.forward(output, attention_mask.clone());
        }
        output
    }
}

/// Single transformer layer with self-attention and feed-forward
#[derive(Module, Debug)]
pub struct TransformerLayer<B: Backend> {
    attention: MultiHeadAttention<B>,
    feed_forward: FeedForward<B>,
    norm1: LayerNorm<B>,
    norm2: LayerNorm<B>,
    dropout: Dropout,
}

#[derive(Config)]
struct TransformerLayerConfig {
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    dropout: f64,
}

impl TransformerLayerConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> TransformerLayer<B> {
        let attention = MultiHeadAttentionConfig::new(
            self.hidden_size,
            self.num_heads,
            self.dropout,
        )
        .init(device);

        let feed_forward = FeedForwardConfig::new(
            self.hidden_size,
            self.intermediate_size,
            self.dropout,
        )
        .init(device);

        let norm1 = LayerNormConfig::new(self.hidden_size).init(device);
        let norm2 = LayerNormConfig::new(self.hidden_size).init(device);
        let dropout = DropoutConfig::new(self.dropout).init();

        TransformerLayer {
            attention,
            feed_forward,
            norm1,
            norm2,
            dropout,
        }
    }
}

impl<B: Backend> TransformerLayer<B> {
    fn forward(&self, x: Tensor<B, 3>, attention_mask: Tensor<B, 2>) -> Tensor<B, 3> {
        // Self-attention with residual
        let normed = self.norm1.forward(x.clone());
        let attended = self.attention.forward(normed, attention_mask);
        let x = x + self.dropout.forward(attended);

        // Feed-forward with residual
        let normed = self.norm2.forward(x.clone());
        let fed_forward = self.feed_forward.forward(normed);
        x + self.dropout.forward(fed_forward)
    }
}

/// Multi-head self-attention
#[derive(Module, Debug)]
pub struct MultiHeadAttention<B: Backend> {
    query: Linear<B>,
    key: Linear<B>,
    value: Linear<B>,
    output: Linear<B>,
    num_heads: usize,
    head_dim: usize,
    dropout: Dropout,
}

#[derive(Config)]
struct MultiHeadAttentionConfig {
    hidden_size: usize,
    num_heads: usize,
    dropout: f64,
}

impl MultiHeadAttentionConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> MultiHeadAttention<B> {
        let head_dim = self.hidden_size / self.num_heads;
        assert_eq!(
            self.hidden_size % self.num_heads,
            0,
            "hidden_size must be divisible by num_heads"
        );

        let query = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let key = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let value = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let output = LinearConfig::new(self.hidden_size, self.hidden_size).init(device);
        let dropout = DropoutConfig::new(self.dropout).init();

        MultiHeadAttention {
            query,
            key,
            value,
            output,
            num_heads: self.num_heads,
            head_dim,
            dropout,
        }
    }
}

impl<B: Backend> MultiHeadAttention<B> {
    fn forward(&self, x: Tensor<B, 3>, attention_mask: Tensor<B, 2>) -> Tensor<B, 3> {
        let [batch_size, seq_len, hidden_size] = x.dims();

        // Project to Q, K, V
        let q = self.query.forward(x.clone());
        let k = self.key.forward(x.clone());
        let v = self.value.forward(x);

        // Reshape for multi-head attention
        let q = self.reshape_for_attention(q, batch_size, seq_len);
        let k = self.reshape_for_attention(k, batch_size, seq_len);
        let v = self.reshape_for_attention(v, batch_size, seq_len);

        // Scaled dot-product attention
        let scores = q.matmul(k.transpose()) / (self.head_dim as f64).sqrt();

        // Apply attention mask
        let mask_expanded = attention_mask
            .unsqueeze_dim(1)
            .unsqueeze_dim(2)
            .repeat_dim(1, self.num_heads);

        let scores = scores + (mask_expanded * -10000.0);

        // Softmax and apply to values
        let attention_weights = burn::tensor::activation::softmax(scores, 3);
        let attention_weights = self.dropout.forward(attention_weights);
        let context = attention_weights.matmul(v);

        // Reshape back
        let context = self.reshape_from_attention(context, batch_size, seq_len);

        // Output projection
        self.output.forward(context)
    }

    fn reshape_for_attention(&self, x: Tensor<B, 3>, batch_size: usize, seq_len: usize) -> Tensor<B, 4> {
        // [batch, seq, hidden] -> [batch, heads, seq, head_dim]
        x.reshape([batch_size, seq_len, self.num_heads, self.head_dim])
            .swap_dims(1, 2)
    }

    fn reshape_from_attention(&self, x: Tensor<B, 4>, batch_size: usize, seq_len: usize) -> Tensor<B, 3> {
        // [batch, heads, seq, head_dim] -> [batch, seq, hidden]
        x.swap_dims(1, 2)
            .reshape([batch_size, seq_len, self.num_heads * self.head_dim])
    }
}

/// Feed-forward network
#[derive(Module, Debug)]
pub struct FeedForward<B: Backend> {
    linear1: Linear<B>,
    linear2: Linear<B>,
    dropout: Dropout,
}

#[derive(Config)]
struct FeedForwardConfig {
    hidden_size: usize,
    intermediate_size: usize,
    dropout: f64,
}

impl FeedForwardConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> FeedForward<B> {
        let linear1 = LinearConfig::new(self.hidden_size, self.intermediate_size).init(device);
        let linear2 = LinearConfig::new(self.intermediate_size, self.hidden_size).init(device);
        let dropout = DropoutConfig::new(self.dropout).init();

        FeedForward {
            linear1,
            linear2,
            dropout,
        }
    }
}

impl<B: Backend> FeedForward<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = self.linear1.forward(x);
        let x = burn::tensor::activation::gelu(x);
        let x = self.dropout.forward(x);
        self.linear2.forward(x)
    }
}

