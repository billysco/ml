# Architecture Documentation

## System Overview

The Embedding Finetuning Platform is a full-stack application designed to make it easy to finetune, quantize, and deploy embedding models. The architecture follows clean separation of concerns with distinct layers for domain logic, ML operations, persistence, and API.

## High-Level Architecture

```
┌─────────────┐
│   Browser   │
└──────┬──────┘
       │ HTTP/JSON
       ▼
┌─────────────────────────────┐
│     Next.js Frontend        │
│  - Model Garden UI          │
│  - Training Config UI       │
│  - Job Monitoring           │
│  - Artifact Management      │
└──────┬──────────────────────┘
       │ REST API
       ▼
┌─────────────────────────────┐
│    Axum Backend API         │
│  - Route Handlers           │
│  - Request Validation       │
│  - Response Serialization   │
└──┬────────┬─────────────────┘
   │        │
   │        └─────────────┐
   ▼                      ▼
┌──────────┐      ┌──────────────┐
│  Domain  │      │   Core-ML    │
│  Types   │      │  - Training  │
└──────────┘      │  - Quant.    │
                  │  - Inference │
                  └──────┬───────┘
                         │
                         ▼
                  ┌──────────────┐
                  │     Burn     │
                  │  ML Framework│
                  └──────────────┘
       
┌─────────────────────────────┐
│    Background Worker        │
│  - Poll for jobs            │
│  - Execute training         │
│  - Update progress          │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│     MySQL Database          │
│  - Training samples         │
│  - Job state                │
│  - Job events               │
│  - Artifacts metadata       │
└─────────────────────────────┘
```

## Rust Crate Structure

### `domain` Crate

**Purpose**: Shared types and data structures used across all crates.

**Key Types**:
- `ModelConfig`: Metadata about available models
- `TrainingSample`: Input data for training
- `TrainingConfig`: Hyperparameters for a training run
- `JobStatus`: Enum representing job lifecycle states
- `Precision`: Quantization precision levels
- `ArtifactMetadata`: Information about trained model artifacts

**Philosophy**: Pure data structures with minimal logic. All types are serializable for API and database use.

### `jobs` Crate

**Purpose**: Job management, persistence, and worker logic.

**Components**:
- `JobRepository`: Database access layer for jobs
  - Create, read, update job records
  - Manage job events/logs
  - Query by status or model
  
- `TrainingWorker`: Background worker implementation
  - Polls database for queued jobs
  - Transitions jobs through lifecycle
  - Integrates with core-ml for actual training

**Design Notes**:
- Repository pattern for database abstraction
- Worker can be run in-process or as separate service
- All database queries use sqlx with compile-time checking

### `core-ml` Crate

**Purpose**: All machine learning operations using Burn framework.

**Modules**:

#### `model_garden`
- Static catalog of available models
- Metadata about dimensions, sizes, use cases
- Thread-safe singleton access

#### `models`
- `EmbeddingModel` trait: Common interface for all models
- Implementation abstractions for Burn-based models
- Extensible to support different architectures

#### `training`
- `EmbeddingTrainer`: Orchestrates the training pipeline
- `TrainingDataset`: Converts database samples to Burn batches
- Progress callbacks for real-time updates

#### `quantization`
- `ModelQuantizer`: Multi-precision quantization with quality checks
- Evaluation on validation data
- Selection logic for best precision/quality tradeoff

#### `inference`
- `InferenceEngine`: Load and run inference on trained models
- Support for all precision types
- Batch processing for efficiency

#### `download`
- `ModelDownloader`: Fetch models from Hugging Face or disk
- Caching to avoid repeated downloads
- Format conversion if needed

**Design Philosophy**:
- Isolate all ML framework details here
- Clean interfaces for the rest of the system
- Placeholder implementations allow testing API without GPU

### `backend-api` Crate

**Purpose**: HTTP server and API endpoints.

**Structure**:
```
backend-api/
├── main.rs           # Server initialization, middleware setup
├── config.rs         # Configuration from environment
├── state.rs          # Shared application state
├── routes.rs         # Route definitions
├── error.rs          # Error handling and HTTP responses
└── handlers/
    ├── health.rs     # Health check
    ├── models.rs     # Model garden endpoints
    ├── training.rs   # Training job endpoints
    ├── artifacts.rs  # Artifact management
    └── inference.rs  # Embedding generation
```

**Key Patterns**:
- Thin handlers: Minimal logic, delegate to services
- Shared state via `Arc<AppState>`
- Consistent error handling with `ApiError`
- CORS and tracing middleware

**Endpoints**:
- `GET /health`: Service health
- `GET /api/models`: List models
- `GET /api/models/:id`: Model details + training history
- `POST /api/train`: Start training job
- `GET /api/train/:id`: Job status
- `GET /api/train/:id/events`: Job logs
- `GET /api/artifacts/:model_id`: List artifacts
- `POST /api/embed`: Generate embeddings

## Frontend Architecture

### Technology Stack
- **Next.js 14**: React framework with app router
- **TypeScript**: Type-safe development
- **TailwindCSS**: Utility-first styling
- **SWR**: Data fetching and caching (implicit via useEffect)

### Page Structure

```
src/app/
├── page.tsx                    # Landing page
├── models/
│   ├── page.tsx               # Model garden listing
│   └── [id]/
│       ├── page.tsx           # Model detail
│       └── finetune/
│           └── page.tsx       # Training config form
└── jobs/
    ├── page.tsx               # All jobs listing
    └── [id]/
        └── page.tsx           # Job detail with progress
```

### Key Components

- **Navigation**: Persistent nav bar with routing
- **ModelCard**: Display model in grid
- **StatusBadge**: Color-coded job status
- **ProgressBar**: Visual training progress
- **FormField**: Reusable form input with validation

### API Client (`src/lib/api.ts`)

Centralized API calls with TypeScript types:
- `getModels()`: Fetch model garden
- `startTraining()`: Submit training job
- `getTrainingJob()`: Poll for job status
- etc.

**Error Handling**: All API calls throw errors that components can catch and display.

## Data Flow Examples

### Starting a Training Job

1. User fills out form on `/models/:id/finetune`
2. Form submits `TrainingConfig` to frontend API client
3. `api.startTraining()` sends POST to `/api/train`
4. Backend handler validates model exists
5. `JobRepository.create_job()` inserts to database
6. Returns `job_id` and status
7. Frontend navigates to `/jobs/:job_id`

### Background Training Process

1. Worker polls database: `JobRepository.get_next_queued_job()`
2. Finds job, updates status to "running"
3. Worker loads model via `core-ml`
4. Streams training samples from database
5. `EmbeddingTrainer.train()` runs training loop
6. Progress updates written to `training_job_events`
7. On completion, runs quantization
8. Saves artifacts to disk and metadata to database
9. Updates job status to "completed"

### Real-Time Progress Monitoring

1. Job detail page polls `/api/train/:id` every 3 seconds
2. Backend fetches from database
3. Returns current progress (epoch, loss, etc.)
4. Frontend updates UI with progress bar and metrics
5. Once job completes, shows artifacts section

## Database Schema

### `training_samples`
User's training data in JSON format.

**Columns**:
- `id`: Primary key
- `model_id`: Optional targeting
- `payload`: JSON (text, labels, etc.)
- `created_at`, `updated_at`: Timestamps

### `training_jobs`
State of each finetuning job.

**Columns**:
- `id`: UUID primary key
- `model_id`: Which model to finetune
- `status`: Current lifecycle stage
- `config`: JSON of hyperparameters
- `progress`: JSON of current metrics
- `error_message`: If failed
- `created_at`, `started_at`, `completed_at`: Timestamps

### `training_job_events`
Log entries for each job.

**Columns**:
- `id`: Auto-increment
- `job_id`: Foreign key to `training_jobs`
- `event_type`: info, progress, warning, error, metric
- `message`: Log message
- `metrics`: Optional JSON
- `created_at`: Timestamp

### `model_artifacts`
Metadata about trained model files.

**Columns**:
- `id`: UUID
- `model_id`, `job_id`: References
- `precision`: fp32, fp16, int8, int4
- `metadata`: JSON with training info
- `file_path`: Path to artifact
- `estimated_size_mb`: File size
- `is_recommended`: Best variant flag
- `created_at`: Timestamp

## Quantization Strategy

### Goal
Find the smallest model that meets quality requirements.

### Process

1. **Train Full Precision**: Initial training in FP32
2. **Generate Variants**: Create FP16, INT8, INT4 versions
3. **Evaluate Each**: Run validation set through each variant
4. **Compute Degradation**: Compare metric vs FP32 baseline
5. **Apply Threshold**: Keep variants within max_metric_drop (default 5%)
6. **Select Smallest**: Among passing variants, choose lowest size

### Quality Metrics
- Primary: Task-specific metric (accuracy, similarity, etc.)
- Secondary: Cosine distance drift on embeddings

### Storage
Each variant stored separately:
```
artifacts/
└── model_id/
    └── job_id/
        ├── fp32/
        │   ├── model.bin
        │   └── metadata.json
        ├── fp16/
        │   ├── model.bin
        │   └── metadata.json
        └── int8/
            ├── model.bin
            └── metadata.json
```

## Configuration Management

### Environment Variables

**Backend**:
- `DATABASE_URL`: Connection string
- `HOST`, `PORT`: Server binding
- `ARTIFACTS_DIR`: Where to store models
- `MODELS_CACHE_DIR`: Downloaded base models
- `ENABLE_WORKER`: Run worker in this process
- `RUST_LOG`: Logging configuration

**Frontend**:
- `NEXT_PUBLIC_API_URL`: Backend endpoint

### Defaults
Sensible defaults for local development:
- Database: `localhost:3306`
- Port: `3000`
- Worker: Enabled
- Directories: `./artifacts`, `./models_cache`

## Deployment Strategies

### Single Server (Simple)
- Run backend with `ENABLE_WORKER=true`
- Frontend as separate Next.js app
- Single database instance

### Distributed (Production)
- Multiple backend API instances (no worker)
- Dedicated worker instances polling database
- Load balancer in front of API
- Replicated database or SingleStore cluster
- Shared storage (NFS, S3) for artifacts

### Docker Compose
Provided `docker-compose.yml` sets up:
- MySQL database
- Backend with worker
- Frontend
- Persistent volumes for data

## Observability

### Logging
- Structured logs via `tracing` crate
- Configurable levels via `RUST_LOG`
- Request/response tracing with `tower-http`

### Metrics (Future)
- Prometheus exporter for backend metrics
- Training metrics stored in database
- Frontend can query and visualize

### Tracing (Future)
- OpenTelemetry integration
- Distributed tracing across services

## Security Considerations

### Current State
- Basic CORS (allows all origins in dev)
- No authentication/authorization

### Production Recommendations
- Add JWT or session-based auth
- Rate limiting on API endpoints
- HTTPS termination at load balancer
- Restricted CORS to known origins
- Database connection over TLS
- Secrets management (Vault, AWS Secrets Manager)

## Testing Strategy

### Unit Tests
- Domain logic (serialization, status transitions)
- Quantization selection logic
- Training configuration validation

### Integration Tests
- End-to-end API tests with test database
- Job lifecycle verification
- Model loading and inference

### Frontend Tests
- Component rendering
- Form validation
- API client error handling

## Future Extensions

### Model Support
- More architectures (GPT, T5, cross-encoders)
- LoRA and other parameter-efficient methods
- Adapter layers

### Training
- Multi-GPU training
- Distributed training across machines
- Curriculum learning
- Hyperparameter tuning (Optuna, Ray Tune)

### Quantization
- More formats (GGUF, GPTQ, AWQ)
- Mixed precision strategies
- Dynamic quantization at runtime

### Deployment
- One-click deploy to inference services
- Model versioning and rollback
- A/B testing support
- Auto-scaling based on load

### Monitoring
- Real-time training metrics dashboard
- Anomaly detection
- Cost tracking and budgets

