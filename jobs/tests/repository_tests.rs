use domain::{JobStatus, TrainingConfig};
use jobs::JobError;

#[test]
fn test_job_status_transitions() {
    // Test that status enum is working correctly
    assert!(!JobStatus::Queued.is_terminal());
    assert!(!JobStatus::Running.is_terminal());
    assert!(JobStatus::Completed.is_terminal());
    assert!(JobStatus::Failed.is_terminal());
    assert!(JobStatus::Canceled.is_terminal());
}

#[test]
fn test_training_config_defaults() {
    use serde_json::json;
    
    // Test that default values work correctly
    let config_json = json!({
        "model_id": "test-model"
    });
    
    let config: TrainingConfig = serde_json::from_value(config_json).unwrap();
    
    assert_eq!(config.model_id, "test-model");
    assert_eq!(config.batch_size, 32);
    assert_eq!(config.epochs, 3);
    assert_eq!(config.learning_rate, 2e-5);
    assert_eq!(config.validation_split, 0.1);
    assert_eq!(config.freeze_transformer, false);
}

