# Model Download System

This document describes the Python-based model download system that integrates with Hugging Face to download models in ONNX format for use with the Burn ML framework.

## Overview

The download system consists of:

1. **Python Script** (`scripts/download_model.py`) - Downloads models from Hugging Face Hub and converts them to ONNX format
2. **Rust Module** (`core-ml/src/download.rs`) - Provides a Rust API that calls the Python script
3. **Dependencies** (`requirements.txt`) - Python packages needed for downloading and conversion

## Architecture

```
┌─────────────────────┐
│   Rust Application  │
│  (Backend API, etc) │
└──────────┬──────────┘
           │
           │ ModelDownloader::download_model()
           ▼
    ┌──────────────┐
    │  download.rs │  (Rust wrapper)
    └──────┬───────┘
           │
           │ std::process::Command
           ▼
┌────────────────────────┐
│  download_model.py     │  (Python script)
└──────┬─────────────────┘
       │
       ├─► HuggingFace Hub API
       │   (downloads model files)
       │
       ├─► Optimum ONNX Runtime
       │   (converts to ONNX)
       │
       └─► Local Cache
           (models_cache/)
```

## Why Python?

1. **HuggingFace Ecosystem** - The official `huggingface-hub` library provides robust model downloading
2. **ONNX Export** - The `optimum` library handles complex ONNX conversions with fallbacks
3. **Model Compatibility** - Python ensures compatibility with the vast HuggingFace model ecosystem
4. **Rapid Development** - Easier to maintain model conversion logic in Python

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Internet connection for downloading models

### Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `huggingface-hub>=0.20.0` - HuggingFace Hub API client
- `optimum[onnxruntime]>=1.16.0` - ONNX model optimization and conversion
- `transformers>=4.36.0` - Transformer model handling
- `torch>=2.1.0` - PyTorch for model export
- `onnx>=1.15.0` - ONNX format support
- `onnxruntime>=1.16.0` - ONNX runtime

## Usage

### 1. Python Command Line

Download a model directly:

```bash
python scripts/download_model.py \
  --repository sentence-transformers/all-MiniLM-L6-v2 \
  --model-id all-minilm-l6-v2 \
  --cache-dir ./models_cache
```

List available models:

```bash
python scripts/download_model.py --list
```

Force re-download:

```bash
python scripts/download_model.py \
  --repository sentence-transformers/all-MiniLM-L6-v2 \
  --model-id all-minilm-l6-v2 \
  --force
```

### 2. Rust API

Use the `ModelDownloader` struct in your Rust code:

```rust
use core_ml::download::ModelDownloader;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let downloader = ModelDownloader::default();
    
    // Download model from HuggingFace
    let model_path = downloader.download_model(
        "sentence-transformers/all-MiniLM-L6-v2",
        "all-minilm-l6-v2"
    ).await?;
    
    // Get tokenizer
    let tokenizer = downloader.get_tokenizer("all-minilm-l6-v2").await?;
    
    // Get ONNX model path
    let onnx_path = downloader.get_onnx_path("all-minilm-l6-v2").await?;
    
    Ok(())
}
```

### 3. Example Program

Run the included example:

```bash
cargo run --example download_models
```

This example:
- Lists all models in the model garden
- Downloads a sample model (all-MiniLM-L6-v2)
- Loads the tokenizer and tests it
- Displays model information and file sizes

## Output Structure

Downloaded models are stored in this structure:

```
models_cache/
└── all-minilm-l6-v2/
    ├── model.onnx              # ONNX model file (for Burn)
    ├── onnx_model.onnx         # Alternative ONNX file (from Optimum)
    ├── tokenizer.json          # Fast tokenizer (Rust-compatible)
    ├── tokenizer_config.json   # Tokenizer configuration
    ├── special_tokens_map.json # Special token mappings
    ├── vocab.txt               # Vocabulary file
    ├── config/                 # Additional config files
    │   ├── config.json         # Model architecture config
    │   └── ...
    ├── metadata.txt            # Download metadata
    └── hf_cache/              # HuggingFace cache (internal)
```

## Key Files

### `model.onnx` / `onnx_model.onnx`
- **Format**: ONNX (Open Neural Network Exchange)
- **Purpose**: Optimized model ready for inference
- **Compatibility**: Can be loaded by Burn framework
- **Size**: Typically 90MB - 500MB depending on model

### `tokenizer.json`
- **Format**: JSON (HuggingFace Tokenizers format)
- **Purpose**: Fast tokenization in Rust
- **Compatibility**: Works with `tokenizers` Rust crate
- **Usage**: Convert text to token IDs for model input

### `metadata.txt`
- **Format**: Plain text
- **Purpose**: Track download provenance
- **Contents**: Repository ID, model ID, format info

## Supported Models

The system works with most HuggingFace transformer models:

### Sentence Transformers (Recommended)
- `sentence-transformers/all-MiniLM-L6-v2` (Fast, 384-dim)
- `sentence-transformers/all-mpnet-base-v2` (High quality, 768-dim)
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Multilingual)
- `sentence-transformers/msmarco-MiniLM-L6-cos-v5` (Search optimized)

### BGE Models
- `BAAI/bge-small-en-v1.5` (English embeddings)
- `BAAI/bge-base-en-v1.5` (Larger English model)
- `BAAI/bge-large-en-v1.5` (Best quality)

### E5 Models
- `intfloat/e5-small-v2` (Efficient embeddings)
- `intfloat/e5-base-v2` (Balanced performance)
- `intfloat/e5-large-v2` (High quality)

### BERT Variants
- `bert-base-uncased` (Classic BERT)
- `distilbert-base-uncased` (Lightweight BERT)
- `roberta-base` (RoBERTa)

## ONNX Conversion Process

The Python script performs the following steps:

1. **Download**: Fetches model weights from HuggingFace Hub
2. **Load**: Loads the model using Transformers library
3. **Export**: Converts to ONNX using Optimum or torch.onnx
4. **Optimize**: Applies ONNX runtime optimizations
5. **Validate**: Ensures the exported model works correctly
6. **Save**: Writes ONNX file to local cache

### Fallback Mechanisms

If the primary ONNX export fails, the script tries:

1. **Optimum Export** (Primary method)
   - Uses `ORTModelForFeatureExtraction.from_pretrained(export=True)`
   - Most reliable for supported models
   - Includes optimizations

2. **Manual PyTorch Export** (Fallback)
   - Uses `torch.onnx.export()`
   - Works when Optimum doesn't support the architecture
   - Requires dummy input for tracing

## Integration with Burn

After downloading ONNX models, you can use them with Burn:

### Option 1: Direct ONNX Loading (Future)
```rust
// When Burn adds native ONNX support
let model = BurnModel::from_onnx("models_cache/all-minilm-l6-v2/model.onnx")?;
```

### Option 2: Convert ONNX to Burn Format
```rust
// Use burn-import crate to convert ONNX to Burn's native format
burn_import::onnx::convert(
    "models_cache/all-minilm-l6-v2/model.onnx",
    "models_cache/all-minilm-l6-v2/burn_model"
)?;
```

### Option 3: Fine-tune from Scratch
```rust
// Initialize model architecture and fine-tune from ONNX weights
let model = MyModel::from_onnx_weights("models_cache/...")?;
```

## Testing

### Automated Test Scripts

**Linux/macOS:**
```bash
./scripts/test_download.sh
```

**Windows:**
```powershell
.\scripts\test_download.ps1
```

These scripts:
1. Check Python installation
2. Install dependencies
3. List available models
4. Download a test model
5. Verify ONNX and tokenizer files
6. Display file sizes
7. Clean up test cache

### Manual Testing

Test the Python script:
```bash
python scripts/download_model.py --list
python scripts/download_model.py \
  --repository sentence-transformers/all-MiniLM-L6-v2 \
  --model-id test-model \
  --cache-dir ./test_cache
```

Test the Rust API:
```bash
cargo run --example download_models
```

## Troubleshooting

### Python Not Found

**Error**: `Failed to execute Python script`

**Solution**:
```rust
// Use custom Python command
let downloader = ModelDownloader::with_python_cmd(
    "./models_cache",
    "python"  // Try "python" instead of "python3" on Windows
);
```

### Missing Dependencies

**Error**: `Required package not found: huggingface_hub`

**Solution**:
```bash
pip install -r requirements.txt --upgrade
```

### HuggingFace Authentication

Some models require authentication:

```bash
pip install huggingface-hub[cli]
huggingface-cli login
```

### ONNX Conversion Fails

**Error**: `ONNX export failed`

**Causes**:
- Insufficient memory
- Unsupported model architecture
- Missing dependencies

**Solutions**:
1. Ensure 8GB+ RAM available
2. Try a smaller model first
3. Check model is compatible with ONNX export
4. Update dependencies: `pip install --upgrade optimum transformers`

### Large Models Timeout

For very large models (>1GB):
- Increase download timeout
- Use a faster internet connection
- Download during off-peak hours

### Windows Path Issues

**Error**: Path separators causing issues

**Solution**: The code handles Windows paths automatically using `std::path::PathBuf`.

## Performance

### Download Times (Approximate)

| Model | Size | Download | Conversion | Total |
|-------|------|----------|------------|-------|
| all-MiniLM-L6-v2 | 90MB | 30s | 45s | 1.5min |
| all-mpnet-base-v2 | 438MB | 2min | 90s | 3.5min |
| bge-large-en-v1.5 | 1.3GB | 5min | 3min | 8min |

*Times vary based on internet speed and hardware*

### Disk Space

- **Model files**: 90MB - 1.5GB per model
- **Cache overhead**: ~20% additional space
- **Recommend**: 5GB free space for 3-5 models

### Memory Requirements

- **Small models** (MiniLM): 2GB RAM
- **Medium models** (MPNet): 4GB RAM
- **Large models** (BGE-Large): 8GB+ RAM

## Advanced Configuration

### Custom Cache Directory

```rust
let downloader = ModelDownloader::new("/custom/cache/path");
```

### Custom Python Environment

```rust
let downloader = ModelDownloader::with_python_cmd(
    "./models_cache",
    "/path/to/venv/bin/python3"
);
```

### Batch Download

Download multiple models:

```bash
for model in all-minilm-l6-v2 all-mpnet-base-v2 msmarco-minilm-l6; do
  python scripts/download_model.py \
    --repository sentence-transformers/$model \
    --model-id $model
done
```

## API Reference

### Rust API: `ModelDownloader`

#### Constructor Methods

```rust
// Default constructor (uses ./models_cache)
ModelDownloader::default()

// Custom cache directory
ModelDownloader::new("./my_cache")

// Custom Python command
ModelDownloader::with_python_cmd("./cache", "python3")
```

#### Download Methods

```rust
// Download model (skips if already cached)
async fn download_model(&self, repository: &str, model_id: &str) 
    -> Result<PathBuf>

// Force re-download
async fn download_model_force(&self, repository: &str, model_id: &str) 
    -> Result<PathBuf>
```

#### Access Methods

```rust
// Get model cache directory path
async fn get_model_path(&self, model_id: &str) -> Result<PathBuf>

// Get ONNX model file path
async fn get_onnx_path(&self, model_id: &str) -> Result<PathBuf>

// Load tokenizer
async fn get_tokenizer(&self, model_id: &str) -> Result<Tokenizer>
```

### Python API: `download_model.py`

#### Command Line Arguments

```
--repository, -r    HuggingFace repository ID (required)
--model-id, -m      Local model identifier (required)
--cache-dir, -c     Cache directory (default: ./models_cache)
--force, -f         Force re-download
--list, -l          List available models
```

#### Functions

```python
def download_model_as_onnx(
    repository: str,
    model_id: str,
    cache_dir: str = "./models_cache",
    force_download: bool = False
) -> Path

def download_with_fallback(
    repository: str,
    model_id: str,
    cache_dir: str = "./models_cache"
) -> Path
```

## Security Considerations

1. **Model Provenance**: Only download from trusted HuggingFace repositories
2. **Code Execution**: The Python script executes downloaded model code during ONNX conversion
3. **Disk Space**: Malicious models could fill disk space
4. **Network**: Downloads occur over HTTPS

### Best Practices

- Verify model repositories before downloading
- Use official `sentence-transformers` and `BAAI` models
- Monitor disk space usage
- Keep dependencies updated
- Use virtual environments for Python packages

## Future Enhancements

### Planned Features

1. **Direct Burn Import**: Native ONNX to Burn conversion
2. **Model Verification**: SHA256 checksums for downloaded files
3. **Progress Callbacks**: Real-time download progress in Rust
4. **Parallel Downloads**: Download multiple models simultaneously
5. **Model Quantization**: Automatic quantization during download
6. **Cloud Storage**: Support for S3/GCS model storage
7. **Model Registry**: Centralized model version management

### Contributing

To improve the download system:

1. Add support for new model formats
2. Optimize ONNX conversion
3. Improve error handling
4. Add progress reporting
5. Update model garden with new models

## Resources

- [HuggingFace Hub Documentation](https://huggingface.co/docs/hub/index)
- [ONNX Documentation](https://onnx.ai/onnx/)
- [Optimum Documentation](https://huggingface.co/docs/optimum/index)
- [Burn ML Framework](https://github.com/tracel-ai/burn)
- [Tokenizers Documentation](https://huggingface.co/docs/tokenizers/index)

## License

This download system follows the same license as the main project. Downloaded models retain their original licenses from HuggingFace.

