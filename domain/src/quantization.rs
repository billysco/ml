use serde::{Deserialize, Serialize};

/// Configuration for quantization
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationConfig {
    /// Bit widths to try (e.g., 16, 8, 4)
    pub bit_widths: Vec<u8>,
    
    /// Maximum acceptable relative drop in validation metric (e.g., 0.05 = 5%)
    pub max_metric_drop: f32,
    
    /// Maximum acceptable cosine distance drift on held-out corpus
    pub max_cosine_drift: Option<f32>,
    
    /// Number of validation samples to use for quality check
    pub validation_samples: usize,
}

impl Default for QuantizationConfig {
    fn default() -> Self {
        Self {
            bit_widths: vec![16, 8],
            max_metric_drop: 0.05,
            max_cosine_drift: Some(0.02),
            validation_samples: 1000,
        }
    }
}

/// Precision/quantization type for a model
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    FP32,
    FP16,
    INT8,
    INT4,
}

impl Precision {
    /// Relative size compared to FP32 (1.0 = same size, 0.5 = half size, etc.)
    pub fn size_ratio(&self) -> f32 {
        match self {
            Precision::FP32 => 1.0,
            Precision::FP16 => 0.5,
            Precision::INT8 => 0.25,
            Precision::INT4 => 0.125,
        }
    }
    
    /// Convert bit width to precision enum
    pub fn from_bits(bits: u8) -> Option<Self> {
        match bits {
            32 => Some(Precision::FP32),
            16 => Some(Precision::FP16),
            8 => Some(Precision::INT8),
            4 => Some(Precision::INT4),
            _ => None,
        }
    }
    
    pub fn to_bits(&self) -> u8 {
        match self {
            Precision::FP32 => 32,
            Precision::FP16 => 16,
            Precision::INT8 => 8,
            Precision::INT4 => 4,
        }
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Precision::FP32 => write!(f, "fp32"),
            Precision::FP16 => write!(f, "fp16"),
            Precision::INT8 => write!(f, "int8"),
            Precision::INT4 => write!(f, "int4"),
        }
    }
}

/// Result of quantizing a model at a specific precision
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationResult {
    pub precision: Precision,
    pub validation_metric: f32,
    pub metric_drop: f32,
    pub cosine_drift: Option<f32>,
    pub estimated_size_mb: f32,
    pub passes_threshold: bool,
}

/// Metadata about quantization stored with artifacts
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizationMetadata {
    pub precision: Precision,
    pub validation_metric: f32,
    pub baseline_metric: f32,
    pub metric_drop: f32,
    pub estimated_size_mb: f32,
    pub quantization_timestamp: chrono::DateTime<chrono::Utc>,
}

