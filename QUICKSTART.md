# Quick Start Guide

Get the Embedding Finetuning Platform running in 5 minutes.

## Prerequisites

- Rust 1.80+ ([install](https://rustup.rs/))
- Node.js 18+ ([install](https://nodejs.org/))
- MySQL 8.0+ ([install](https://dev.mysql.com/downloads/))
- Python 3.8+ ([install](https://www.python.org/downloads/)) - for model downloading
- Git

## Step 1: Clone and Setup

```bash
# Clone repository (or navigate to the project)
cd fine_tuning

# Copy environment files
cp .env.example .env
cd frontend && cp .env.local.example .env.local && cd ..

# Install Python dependencies for model downloading
pip install -r requirements.txt
```

**Note**: The Python dependencies are required for downloading models from Hugging Face and converting them to ONNX format.

## Step 2: Database Setup

```bash
# Create database
mysql -u root -p -e "CREATE DATABASE finetuning;"

# Run schema
mysql -u root -p finetuning < database/schema.sql
```

Edit `.env` if your database credentials differ:
```bash
DATABASE_URL=mysql://root:password@localhost:3306/finetuning
```

## Step 3: Start Backend

```bash
# Build and run (from project root)
cargo run --bin backend-api

# Or for faster iteration during development
cargo run --bin backend-api --release
```

Backend will start at `http://localhost:3000`

You should see:
```
Starting backend API on 127.0.0.1:3000
Database connection established
Model garden initialized with 5 models
Listening on 127.0.0.1:3000
```

## Step 4: Start Frontend

In a new terminal:

```bash
cd frontend

# Install dependencies
npm install

# Start development server
npm run dev
```

Frontend will start at `http://localhost:3001`

## Step 5: Explore the Application

1. **Open browser**: Navigate to `http://localhost:3001`

2. **Browse Model Garden**: 
   - Click "Browse Model Garden"
   - See 5 curated embedding models
   - Filter by tags (fast, multilingual, etc.)

3. **View Model Details**:
   - Click on any model
   - See full specifications and training history

4. **Start a Finetuning Job**:
   - Click "Start Finetuning" on a model
   - Configure hyperparameters
   - Submit job

5. **Monitor Progress**:
   - View job detail page
   - Watch real-time progress updates
   - See training events

## API Examples

### List Models
```bash
curl http://localhost:3000/api/models
```

### Get Model Details
```bash
curl http://localhost:3000/api/models/all-minilm-l6-v2
```

### Start Training Job
```bash
curl -X POST http://localhost:3000/api/train \
  -H "Content-Type: application/json" \
  -d '{
    "config": {
      "model_id": "all-minilm-l6-v2",
      "batch_size": 32,
      "epochs": 3,
      "learning_rate": 0.00002,
      "validation_split": 0.1,
      "freeze_transformer": false
    }
  }'
```

### Check Job Status
```bash
curl http://localhost:3000/api/train/{job_id}
```

## Using Docker Compose

Alternative quick start with Docker:

```bash
# Start all services
docker-compose up

# Backend: http://localhost:3000
# Frontend: http://localhost:3001
# Database: localhost:3306
```

## Downloading Models

The platform includes a Python-based model downloader that fetches models from Hugging Face and converts them to ONNX format:

### Command Line Download
```bash
# Download a specific model
python scripts/download_model.py \
  --repository sentence-transformers/all-MiniLM-L6-v2 \
  --model-id all-minilm-l6-v2

# List available models
python scripts/download_model.py --list
```

### Programmatic Download (Rust)
```bash
# Run the download example
cargo run --example download_models
```

### From the API
Models are automatically downloaded when you start a training job if they're not already cached locally.

## Adding Training Data

Insert sample data into the database:

```sql
INSERT INTO training_samples (model_id, payload) VALUES
('all-minilm-l6-v2', '{"text": "This is a sample sentence", "label": "example"}'),
('all-minilm-l6-v2', '{"text": "Another training sample", "label": "example"}');
```

Or use the similarity format:

```sql
INSERT INTO training_samples (model_id, payload) VALUES
('all-minilm-l6-v2', '{"text_a": "First text", "text_b": "Similar text", "label": "similar"}'),
('all-minilm-l6-v2', '{"text_a": "Different text", "text_b": "Unrelated content", "label": "dissimilar"}');
```

## Troubleshooting

### Backend won't start

**Database connection error**:
- Check MySQL is running: `mysql -u root -p`
- Verify credentials in `.env`
- Ensure database exists: `SHOW DATABASES;`

**Port already in use**:
- Change `PORT=3001` in `.env`
- Or kill process on port 3000

### Frontend won't connect to backend

**CORS error**:
- Backend is configured to allow all origins in development
- Check backend is running on port 3000
- Verify `NEXT_PUBLIC_API_URL` in `frontend/.env.local`

### Worker not processing jobs

**Jobs stuck in "queued"**:
- Check `ENABLE_WORKER=true` in `.env`
- Look for worker logs in backend console
- Worker polls every 5 seconds by default

### Build errors

**Rust compilation errors**:
```bash
# Update Rust
rustup update

# Clean build
cargo clean
cargo build
```

**Node/npm errors**:
```bash
cd frontend
rm -rf node_modules package-lock.json
npm install
```

**Python/Model download errors**:
```bash
# Ensure Python 3.8+ is installed
python3 --version

# Reinstall Python dependencies
pip install -r requirements.txt --upgrade

# On Windows, you might need to use 'python' instead of 'python3'
python --version
```

### Model download fails

**HuggingFace connection issues**:
- Check internet connection
- Some models require HuggingFace authentication:
  ```bash
  pip install huggingface-hub[cli]
  huggingface-cli login
  ```

**ONNX conversion errors**:
- Ensure sufficient RAM for model conversion
- For large models, use a machine with 8GB+ RAM
- Check `scripts/README.md` for detailed troubleshooting

## Next Steps

- Read [README.md](README.md) for detailed documentation
- See [ARCHITECTURE.md](ARCHITECTURE.md) for system design
- Check [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) for what's implemented
- Review [CONTRIBUTING.md](CONTRIBUTING.md) to contribute

## Production Deployment

For production, see README.md for:
- Docker deployment
- Environment variable configuration
- Database scaling
- Distributed workers
- Monitoring setup

## Support

Found a bug or have questions?
- Open an issue on GitHub
- Check existing issues for solutions
- Contribute fixes via pull requests

Happy finetuning! 🚀

