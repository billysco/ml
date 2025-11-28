# Quick Command Reference

## Development

### Backend
```bash
# Check compilation
cargo check --workspace

# Build
cargo build --workspace

# Run backend API
cargo run --bin backend-api

# Run tests
cargo test --workspace

# Run with logs
RUST_LOG=debug cargo run --bin backend-api

# Format code
cargo fmt --all

# Lint
cargo clippy --workspace
```

### Frontend
```bash
cd frontend

# Install dependencies
npm install

# Dev server
npm run dev

# Build for production
npm run build

# Start production server
npm start

# Lint
npm run lint
```

## Database

### Setup
```bash
# Create database
mysql -u root -p -e "CREATE DATABASE finetuning;"

# Run schema
mysql -u root -p finetuning < database/schema.sql

# Check tables
mysql -u root -p finetuning -e "SHOW TABLES;"
```

### Insert Test Data
```sql
-- Add training samples
INSERT INTO training_samples (model_id, payload) VALUES
('all-minilm-l6-v2', '{"text": "This is a test sentence", "label": "test"}'),
('all-minilm-l6-v2', '{"text": "Another example text", "label": "example"}');

-- Check data
SELECT * FROM training_samples;
```

## Docker

### Full Stack
```bash
# Start all services
docker-compose up

# Start in background
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down

# Rebuild
docker-compose up --build
```

### Individual Services
```bash
# Backend only
docker build -t finetuning-backend .
docker run -p 3000:3000 finetuning-backend

# Frontend only
cd frontend
docker build -t finetuning-frontend .
docker run -p 3001:3000 finetuning-frontend
```

## API Testing

### Health Check
```bash
curl http://localhost:3000/health | jq
```

### List Models
```bash
curl http://localhost:3000/api/models | jq
```

### Get Model Details
```bash
curl http://localhost:3000/api/models/all-minilm-l6-v2 | jq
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
  }' | jq
```

### Check Job Status
```bash
curl http://localhost:3000/api/train/{job_id} | jq
```

### Get Job Events
```bash
curl http://localhost:3000/api/train/{job_id}/events | jq
```

## Environment Setup

### Backend (.env)
```bash
cat > .env << EOF
DATABASE_URL=mysql://root:password@localhost:3306/finetuning
HOST=127.0.0.1
PORT=3000
ARTIFACTS_DIR=./artifacts
MODELS_CACHE_DIR=./models_cache
ENABLE_WORKER=true
RUST_LOG=backend_api=debug,tower_http=debug
EOF
```

### Frontend (.env.local)
```bash
cd frontend
cat > .env.local << EOF
NEXT_PUBLIC_API_URL=http://localhost:3000
EOF
```

## Useful Development Commands

### Watch for Changes
```bash
# Backend (requires cargo-watch)
cargo install cargo-watch
cargo watch -x 'run --bin backend-api'

# Frontend
cd frontend && npm run dev
```

### Database Migrations
```bash
# Reset database
mysql -u root -p -e "DROP DATABASE IF EXISTS finetuning; CREATE DATABASE finetuning;"
mysql -u root -p finetuning < database/schema.sql
```

### Clean Build
```bash
# Rust
cargo clean
cargo build --workspace

# Frontend
cd frontend
rm -rf node_modules .next
npm install
npm run build
```

## Production Deployment

### Build Release
```bash
# Backend
cargo build --release --bin backend-api

# Frontend
cd frontend
npm run build

# Run production
./target/release/backend-api
cd frontend && npm start
```

### Docker Production
```bash
# Build images
docker build -t finetuning-backend:latest .
docker build -t finetuning-frontend:latest ./frontend

# Run with compose
docker-compose -f docker-compose.yml up -d
```

## Debugging

### View Logs
```bash
# Backend logs
tail -f /path/to/logs

# Docker logs
docker-compose logs -f backend
docker-compose logs -f frontend

# Database logs
docker-compose logs -f db
```

### Check Ports
```bash
# Check if ports are in use
netstat -an | findstr :3000
netstat -an | findstr :3001
netstat -an | findstr :3306
```

### Database Debug
```bash
# Connect to database
mysql -u root -p finetuning

# Show tables
SHOW TABLES;

# Describe table
DESCRIBE training_jobs;

# Query jobs
SELECT id, model_id, status, created_at FROM training_jobs;
```

## Git Commands

### Initial Commit
```bash
git init
git add .
git commit -m "Initial commit: Production-grade embedding finetuning platform with Burn"
```

### Create Branch
```bash
git checkout -b feature/implement-training
git checkout -b feature/add-quantization
```

## Performance Testing

### Load Test
```bash
# Install apache bench
# Windows: download from Apache
# Linux: apt-get install apache2-utils

# Test API
ab -n 1000 -c 10 http://localhost:3000/api/models

# Test with POST
ab -n 100 -c 5 -p payload.json -T application/json http://localhost:3000/api/train
```

## Monitoring

### Check System Resources
```bash
# Docker stats
docker stats

# Memory usage
free -h

# Disk usage
df -h
```

## Backup

### Database Backup
```bash
# Backup
mysqldump -u root -p finetuning > backup.sql

# Restore
mysql -u root -p finetuning < backup.sql
```

### Artifacts Backup
```bash
# Backup artifacts
tar -czf artifacts-backup.tar.gz artifacts/

# Restore
tar -xzf artifacts-backup.tar.gz
```

## Useful Aliases

Add to your `.bashrc` or `.zshrc`:

```bash
alias ft-backend='cargo run --bin backend-api'
alias ft-frontend='cd frontend && npm run dev'
alias ft-test='cargo test --workspace'
alias ft-check='cargo check --workspace'
alias ft-up='docker-compose up'
alias ft-down='docker-compose down'
alias ft-logs='docker-compose logs -f'
```

---

**Tip**: Bookmark this file for quick reference during development!

