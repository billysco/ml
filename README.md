# Embedding Finetuning Platform

A production-grade full-stack application for finetuning embedding models with automatic quantization and deployment.

## Overview

This platform enables users to:
- Browse a curated "model garden" of open-source embedding models
- Finetune models on custom data from a database
- Automatically quantize trained models to the smallest acceptable size
- Download and deploy optimized model artifacts

## Architecture

### Backend (Rust)

Multi-crate Cargo workspace with clear separation of concerns:

- **`domain`**: Shared types and data structures (ModelConfig, TrainingSample, etc.)
- **`jobs`**: Background job types, status management, and database persistence
- **`core-ml`**: ML infrastructure using Burn framework (training, quantization, inference)
- **`backend-api`**: Axum HTTP service with REST APIs and SSE/WebSocket support

**Stack:**
- Rust 1.80+
- Web framework: Axum
- Async runtime: Tokio
- ML framework: Burn (CPU backend)
- Database: sqlx with MySQL/SingleStore
- Observability: tracing, tracing-subscriber

### Frontend (TypeScript/React)

Modern Next.js application with TailwindCSS:

- Model Garden browsing and filtering
- Training configuration and job submission
- Real-time job progress monitoring
- Artifact management and deployment

**Stack:**
- Next.js 14
- TypeScript
- TailwindCSS
- SWR for data fetching

## Getting Started

### Prerequisites

- Rust 1.80 or later
- Node.js 18+ and npm
- MySQL or SingleStore database
- (Optional) Docker for containerized deployment

### Database Setup

1. Create a database:
```sql
CREATE DATABASE finetuning;
```

2. Run the schema:
```bash
mysql -u root -p finetuning < database/schema.sql
```

### Backend Setup

1. Copy environment file:
```bash
cp .env.example .env
```

2. Edit `.env` with your database credentials

3. Build and run:
```bash
cargo build --release
cargo run --bin backend-api
```

The API will start on `http://localhost:3000`

### Frontend Setup

1. Navigate to frontend directory:
```bash
cd frontend
```

2. Install dependencies:
```bash
npm install
```

3. Copy environment file:
```bash
cp .env.local.example .env.local
```

4. Run development server:
```bash
npm run dev
```

The frontend will start on `http://localhost:3001`

## API Endpoints

### Model Garden

- `GET /api/models` - List all available models
- `GET /api/models/:id` - Get model details with training history

### Training Jobs

- `POST /api/train` - Start a new finetuning job
- `GET /api/train/:job_id` - Get job status and progress
- `GET /api/train/:job_id/events` - Get job events/logs

### Artifacts

- `GET /api/artifacts/:model_id` - List artifacts for a model
- `GET /api/artifacts/:model_id/:job_id/:precision` - Download artifact

### Inference

- `POST /api/embed` - Generate embeddings from a trained model

## Model Garden

The platform includes 5 curated embedding models:

1. **All-MiniLM-L6-v2** - Fast, CPU-friendly, 384-dim (22.7M params)
2. **All-MPNet-Base-v2** - High quality, 768-dim (109M params)
3. **Paraphrase-Multilingual-MiniLM-L12-v2** - Multilingual, 384-dim (117M params)
4. **DistilBERT Base NLI** - BERT family, 768-dim (66M params)
5. **MS MARCO MiniLM-L6** - Search optimized, 384-dim (22.7M params)

## Training Pipeline

### Data Format

Training samples are stored in the `training_samples` table with a JSON payload:

```json
{
  "text": "Example text",
  "label": "category"
}
```

Or for similarity training:

```json
{
  "text_a": "First text",
  "text_b": "Second text",
  "label": "similar"
}
```

### Training Process

1. **Job Creation**: User selects model and configures hyperparameters
2. **Queuing**: Job is stored in database with "queued" status
3. **Worker Pickup**: Background worker picks up job and sets to "running"
4. **Training**: Burn-based training loop with periodic progress updates
5. **Quantization**: Automatic quantization to FP16, INT8, INT4 with quality checks
6. **Artifact Selection**: Choose smallest variant meeting quality threshold
7. **Completion**: Job marked "completed" with artifacts ready

### Quantization Strategy

The system automatically:
- Generates multiple quantized variants (FP16, INT8, INT4)
- Evaluates each on held-out validation data
- Computes metric degradation vs full precision
- Selects smallest variant within acceptable degradation threshold (default 5%)

## Configuration

Key environment variables:

- `DATABASE_URL`: MySQL connection string
- `HOST` / `PORT`: Server binding address
- `ARTIFACTS_DIR`: Where to store trained models
- `MODELS_CACHE_DIR`: Where to cache downloaded base models
- `ENABLE_WORKER`: Whether to run background worker in this process
- `RUST_LOG`: Logging level

## Development

### Running Tests

```bash
# Rust tests
cargo test

# Frontend tests
cd frontend && npm test
```

### Code Structure

```
fine_tuning/
├── Cargo.toml              # Workspace definition
├── domain/                 # Shared types
├── jobs/                   # Job management
├── core-ml/               # ML infrastructure
│   ├── model_garden.rs    # Model catalog
│   ├── training.rs        # Training pipeline
│   ├── quantization.rs    # Quantization logic
│   └── inference.rs       # Inference engine
├── backend-api/           # HTTP API
│   ├── handlers/          # API handlers
│   ├── routes.rs          # Route definitions
│   └── main.rs           # Server entry point
├── frontend/              # Next.js app
│   ├── src/app/          # Pages
│   ├── src/components/   # React components
│   └── src/lib/          # Utilities and API client
└── database/             # SQL schema
```

## Production Deployment

### Docker

Build containers:
```bash
docker build -t finetuning-backend .
docker build -t finetuning-frontend ./frontend
```

Run with docker-compose:
```bash
docker-compose up
```

### Considerations

- Use a production database (SingleStore recommended for scale)
- Enable connection pooling (configured in sqlx)
- Run workers as separate processes for horizontal scaling
- Use persistent volumes for artifacts and model cache
- Set up monitoring with tracing exporters (e.g., OpenTelemetry)
- Configure CORS appropriately for your frontend domain

## Future Enhancements

- [ ] Support for more model architectures (GPT-style decoders, cross-encoders)
- [ ] Distributed training across multiple GPUs/machines
- [ ] More quantization methods (GGUF, GPTQ, etc.)
- [ ] Model versioning and A/B testing
- [ ] Fine-grained RBAC and multi-tenancy
- [ ] Integration with model registries (Hugging Face Hub, etc.)
- [ ] Automatic hyperparameter tuning
- [ ] Cost estimation and budget controls

## License

MIT

## Contributing

Contributions welcome! Please see CONTRIBUTING.md for guidelines.

