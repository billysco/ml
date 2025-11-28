use anyhow::Result;
use std::path::Path;
use tokenizers::Tokenizer as HFTokenizer;

/// Wrapper around Hugging Face tokenizer
pub struct Tokenizer {
    tokenizer: HFTokenizer,
    max_length: usize,
}

impl Tokenizer {
    /// Load a tokenizer from a file
    pub fn from_file(path: &Path, max_length: usize) -> Result<Self> {
        let tokenizer = HFTokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?;

        Ok(Self {
            tokenizer,
            max_length,
        })
    }

    /// Load a tokenizer from pretrained model
    /// 
    /// NOTE: This creates a basic tokenizer for demonstration.
    /// In production, you would download from Hugging Face Hub.
    pub fn from_pretrained(_model_id: &str, max_length: usize) -> Result<Self> {
        // For demonstration, create a basic BERT tokenizer
        // In production, download from: https://huggingface.co/{model_id}/resolve/main/tokenizer.json
        
        use tokenizers::models::wordpiece::WordPieceBuilder;
        use tokenizers::normalizers::BertNormalizer;
        use tokenizers::pre_tokenizers::bert::BertPreTokenizer;
        use tokenizers::processors::bert::BertProcessing;

        let mut tokenizer = HFTokenizer::new(
            WordPieceBuilder::default()
                .unk_token("[UNK]".to_string())
                .build()
                .map_err(|e| anyhow::anyhow!("Failed to build tokenizer: {:?}", e))?
        );

        tokenizer.with_normalizer(BertNormalizer::default());
        tokenizer.with_pre_tokenizer(BertPreTokenizer);
        tokenizer.with_post_processor(BertProcessing::default());

        Ok(Self {
            tokenizer,
            max_length,
        })
    }

    /// Encode a single text
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<TokenizedText> {
        let encoding = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| anyhow::anyhow!("Failed to encode text: {}", e))?;

        let input_ids = encoding.get_ids().to_vec();
        let attention_mask = encoding.get_attention_mask().to_vec();

        // Truncate or pad to max_length
        let (input_ids, attention_mask) = self.truncate_or_pad(input_ids, attention_mask);

        Ok(TokenizedText {
            input_ids,
            attention_mask,
            original_length: encoding.len(),
        })
    }

    /// Encode a batch of texts
    pub fn encode_batch(
        &self,
        texts: &[String],
        add_special_tokens: bool,
    ) -> Result<Vec<TokenizedText>> {
        let text_refs: Vec<&str> = texts.iter().map(|s| s.as_str()).collect();
        
        let encodings = self
            .tokenizer
            .encode_batch(text_refs, add_special_tokens)
            .map_err(|e| anyhow::anyhow!("Failed to encode batch: {}", e))?;

        let tokenized_texts = encodings
            .into_iter()
            .map(|encoding| {
                let input_ids = encoding.get_ids().to_vec();
                let attention_mask = encoding.get_attention_mask().to_vec();
                let original_length = encoding.len();

                let (input_ids, attention_mask) = self.truncate_or_pad(input_ids, attention_mask);

                TokenizedText {
                    input_ids,
                    attention_mask,
                    original_length,
                }
            })
            .collect();

        Ok(tokenized_texts)
    }

    /// Truncate or pad sequences to max_length
    fn truncate_or_pad(
        &self,
        mut input_ids: Vec<u32>,
        mut attention_mask: Vec<u32>,
    ) -> (Vec<u32>, Vec<u32>) {
        if input_ids.len() > self.max_length {
            // Truncate
            input_ids.truncate(self.max_length);
            attention_mask.truncate(self.max_length);
        } else if input_ids.len() < self.max_length {
            // Pad
            let pad_len = self.max_length - input_ids.len();
            input_ids.extend(vec![0; pad_len]);
            attention_mask.extend(vec![0; pad_len]);
        }

        (input_ids, attention_mask)
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// Get max length
    pub fn max_length(&self) -> usize {
        self.max_length
    }

    /// Save tokenizer to file
    pub fn save(&self, path: &Path, pretty: bool) -> Result<()> {
        self.tokenizer
            .save(path.to_str().unwrap(), pretty)
            .map_err(|e| anyhow::anyhow!("Failed to save tokenizer: {}", e))?;
        Ok(())
    }
}

/// Tokenized text with input IDs and attention mask
#[derive(Debug, Clone)]
pub struct TokenizedText {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
    pub original_length: usize,
}

impl TokenizedText {
    /// Convert to i64 for Burn tensors
    pub fn input_ids_i64(&self) -> Vec<i64> {
        self.input_ids.iter().map(|&x| x as i64).collect()
    }

    /// Convert attention mask to f32 for Burn tensors
    pub fn attention_mask_f32(&self) -> Vec<f32> {
        self.attention_mask.iter().map(|&x| x as f32).collect()
    }
}

/// Batch of tokenized texts
#[derive(Debug, Clone)]
pub struct TokenizedBatch {
    pub input_ids: Vec<Vec<u32>>,
    pub attention_masks: Vec<Vec<u32>>,
    pub batch_size: usize,
    pub seq_length: usize,
}

impl TokenizedBatch {
    /// Create a batch from individual tokenized texts
    pub fn from_texts(texts: Vec<TokenizedText>) -> Self {
        let batch_size = texts.len();
        let seq_length = if texts.is_empty() {
            0
        } else {
            texts[0].input_ids.len()
        };

        let input_ids = texts.iter().map(|t| t.input_ids.clone()).collect();
        let attention_masks = texts.iter().map(|t| t.attention_mask.clone()).collect();

        Self {
            input_ids,
            attention_masks,
            batch_size,
            seq_length,
        }
    }

    /// Convert to flat i64 vectors for Burn tensors
    pub fn input_ids_flat_i64(&self) -> Vec<i64> {
        self.input_ids
            .iter()
            .flat_map(|ids| ids.iter().map(|&x| x as i64))
            .collect()
    }

    /// Convert attention masks to flat f32 vectors for Burn tensors
    pub fn attention_masks_flat_f32(&self) -> Vec<f32> {
        self.attention_masks
            .iter()
            .flat_map(|mask| mask.iter().map(|&x| x as f32))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires network access
    fn test_tokenizer_from_pretrained() {
        let tokenizer = Tokenizer::from_pretrained("all-minilm-l6-v2", 128);
        assert!(tokenizer.is_ok());

        let tokenizer = tokenizer.unwrap();
        assert!(tokenizer.vocab_size() > 0);
    }

    #[test]
    #[ignore] // Requires network access
    fn test_encode() {
        let tokenizer = Tokenizer::from_pretrained("all-minilm-l6-v2", 128).unwrap();
        let text = "Hello, world!";

        let encoded = tokenizer.encode(text, true);
        assert!(encoded.is_ok());

        let encoded = encoded.unwrap();
        assert_eq!(encoded.input_ids.len(), 128);
        assert_eq!(encoded.attention_mask.len(), 128);
    }

    #[test]
    #[ignore] // Requires network access
    fn test_encode_batch() {
        let tokenizer = Tokenizer::from_pretrained("all-minilm-l6-v2", 128).unwrap();
        let texts = vec!["Hello, world!".to_string(), "How are you?".to_string()];

        let encoded = tokenizer.encode_batch(&texts, true);
        assert!(encoded.is_ok());

        let encoded = encoded.unwrap();
        assert_eq!(encoded.len(), 2);
        assert_eq!(encoded[0].input_ids.len(), 128);
        assert_eq!(encoded[1].input_ids.len(), 128);
    }
}

