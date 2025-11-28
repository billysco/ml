-- Schema for the finetuning application database
-- Compatible with MySQL and SingleStore

-- Training samples table
CREATE TABLE IF NOT EXISTS training_samples (
    id BIGINT PRIMARY KEY AUTO_INCREMENT,
    model_id VARCHAR(255),
    payload JSON NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_model_id (model_id),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Training jobs table
CREATE TABLE IF NOT EXISTS training_jobs (
    id VARCHAR(36) PRIMARY KEY,
    model_id VARCHAR(255) NOT NULL,
    status VARCHAR(20) NOT NULL,
    config JSON NOT NULL,
    progress JSON,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP NULL,
    completed_at TIMESTAMP NULL,
    INDEX idx_model_id (model_id),
    INDEX idx_status (status),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Training job events table (for logs and metrics)
CREATE TABLE IF NOT EXISTS training_job_events (
    id BIGINT PRIMARY KEY AUTO_INCREMENT,
    job_id VARCHAR(36) NOT NULL,
    event_type VARCHAR(20) NOT NULL,
    message TEXT NOT NULL,
    metrics JSON,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (job_id) REFERENCES training_jobs(id) ON DELETE CASCADE,
    INDEX idx_job_id (job_id),
    INDEX idx_created_at (created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Model artifacts table
CREATE TABLE IF NOT EXISTS model_artifacts (
    id VARCHAR(36) PRIMARY KEY,
    model_id VARCHAR(255) NOT NULL,
    job_id VARCHAR(36) NOT NULL,
    precision VARCHAR(10) NOT NULL,
    metadata JSON NOT NULL,
    file_path TEXT NOT NULL,
    estimated_size_mb FLOAT NOT NULL,
    is_recommended BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (job_id) REFERENCES training_jobs(id) ON DELETE CASCADE,
    INDEX idx_model_id (model_id),
    INDEX idx_job_id (job_id),
    INDEX idx_precision (precision),
    INDEX idx_recommended (model_id, is_recommended)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

