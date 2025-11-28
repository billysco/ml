use domain::{ModelArchitecture, ModelConfig};

#[test]
fn test_model_config_serialization() {
    let model = ModelConfig {
        id: "test-model".to_string(),
        display_name: "Test Model".to_string(),
        provider: "test-provider".to_string(),
        repository: "test/repo".to_string(),
        embedding_dim: 768,
        parameter_count_millions: 100.0,
        size_fp32_mb: 400.0,
        intended_use: "Testing".to_string(),
        tags: vec!["test".to_string()],
        finetuning_supported: true,
        architecture: ModelArchitecture::Bert,
    };
    
    // Serialize to JSON
    let json = serde_json::to_string(&model).unwrap();
    
    // Deserialize back
    let deserialized: ModelConfig = serde_json::from_str(&json).unwrap();
    
    assert_eq!(model, deserialized);
}

#[test]
fn test_architecture_serialization() {
    let bert = ModelArchitecture::Bert;
    let json = serde_json::to_string(&bert).unwrap();
    assert_eq!(json, r#""bert""#);
    
    let st = ModelArchitecture::SentenceTransformer;
    let json = serde_json::to_string(&st).unwrap();
    assert_eq!(json, r#""sentencetransformer""#);
}

