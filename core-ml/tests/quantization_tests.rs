use domain::{Precision, QuantizationConfig};

#[test]
fn test_precision_size_ratios() {
    assert_eq!(Precision::FP32.size_ratio(), 1.0);
    assert_eq!(Precision::FP16.size_ratio(), 0.5);
    assert_eq!(Precision::INT8.size_ratio(), 0.25);
    assert_eq!(Precision::INT4.size_ratio(), 0.125);
}

#[test]
fn test_precision_from_bits() {
    assert_eq!(Precision::from_bits(32), Some(Precision::FP32));
    assert_eq!(Precision::from_bits(16), Some(Precision::FP16));
    assert_eq!(Precision::from_bits(8), Some(Precision::INT8));
    assert_eq!(Precision::from_bits(4), Some(Precision::INT4));
    assert_eq!(Precision::from_bits(7), None);
}

#[test]
fn test_quantization_config_defaults() {
    let config = QuantizationConfig::default();
    
    assert_eq!(config.bit_widths, vec![16, 8]);
    assert_eq!(config.max_metric_drop, 0.05);
    assert!(config.max_cosine_drift.is_some());
}

#[test]
fn test_quantization_selection_logic() {
    // Simulate quantization selection
    // This tests the logic that would choose the smallest acceptable model
    
    struct TestResult {
        precision: Precision,
        passes: bool,
        size_mb: f32,
    }
    
    let results = vec![
        TestResult { precision: Precision::FP32, passes: true, size_mb: 100.0 },
        TestResult { precision: Precision::FP16, passes: true, size_mb: 50.0 },
        TestResult { precision: Precision::INT8, passes: true, size_mb: 25.0 },
        TestResult { precision: Precision::INT4, passes: false, size_mb: 12.5 },
    ];
    
    // Should select INT8 (smallest that passes)
    let recommended = results.iter()
        .filter(|r| r.passes)
        .min_by(|a, b| a.size_mb.partial_cmp(&b.size_mb).unwrap());
    
    assert!(recommended.is_some());
    assert_eq!(recommended.unwrap().precision, Precision::INT8);
}

