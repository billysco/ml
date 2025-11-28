# Model Download Scripts

This directory contains Python scripts for downloading and converting models from Hugging Face Hub to ONNX format, which can be used with the Burn ML framework in Rust.

## Setup

### Install Python Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `huggingface-hub` - For downloading models from HuggingFace
- `optimum` - For ONNX model conversion
- `transformers` - For model handling
- `torch` - For model export
- `onnx` and `onnxruntime` - For ONNX support

## Usage

### Command Line Usage

Download a model directly using the Python script:

```bash
python scripts/download_model.py \
  --repository sentence-transformers/all-MiniLM-L6-v2 \
  --model-id all-minilm-l6-v2 \
  --cache-dir ./models_cache
```

### List Available Models

```bash
python scripts/download_model.py --list
```

### Force Re-download

```bash
python scripts/download_model.py \
  --repository sentence-transformers/all-MiniLM-L6-v2 \
  --model-id all-minilm-l6-v2 \
  --force
```

## Rust Integration

The Rust code in `core-ml/src/download.rs` provides a convenient API that calls these Python scripts:

```rust
use core_ml::download::ModelDownloader;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let downloader = ModelDownloader::default();
    
    // Download a model from HuggingFace as ONNX
    let model_path = downloader.download_model(
        "sentence-transformers/all-MiniLM-L6-v2",
        "all-minilm-l6-v2"
    ).await?;
    
    println!("Model downloaded to: {:?}", model_path);
    
    // Get tokenizer
    let tokenizer = downloader.get_tokenizer("all-minilm-l6-v2").await?;
    
    // Get ONNX model path
    let onnx_path = downloader.get_onnx_path("all-minilm-l6-v2").await?;
    
    Ok(())
}
```

## Output Format

Downloaded models are saved in the following structure:

```
models_cache/
└── all-minilm-l6-v2/
    ├── model.onnx              # ONNX model file (for Burn)
    ├── tokenizer.json          # Tokenizer configuration
    ├── tokenizer_config.json   # Tokenizer metadata
    ├── config/                 # Additional config files
    │   ├── config.json
    │   └── ...
    ├── metadata.txt            # Download metadata
    └── hf_cache/              # HuggingFace cache (internal)
```

## Supported Models

The script works with most HuggingFace transformer models, particularly:

- **Sentence Transformers**: `sentence-transformers/*`
- **BERT variants**: `bert-base-uncased`, etc.
- **BGE models**: `BAAI/bge-*`
- **E5 models**: `intfloat/e5-*`
- **Custom models**: Any model that can be exported to ONNX

## ONNX to Burn Conversion

The ONNX models downloaded by this script can be further processed for use with Burn:

1. **Load ONNX in Rust**: Use `onnx` crate to read the model
2. **Convert to Burn format**: Use Burn's model import tools
3. **Optimize**: Apply quantization and optimization as needed

## Troubleshooting

### Python not found

If you get a "Python not found" error from Rust:

```rust
let downloader = ModelDownloader::with_python_cmd("./models_cache", "python");
```

On Windows, you might need to use `"python"` instead of `"python3"`.

### Missing packages

Install all required packages:

```bash
pip install -r requirements.txt
```

### ONNX conversion errors

Some models may not support direct ONNX export. The script has fallback mechanisms:

1. Uses Optimum for automatic conversion (preferred)
2. Falls back to manual PyTorch ONNX export
3. Reports detailed error messages

### Memory issues

For large models, ensure you have sufficient RAM. You can also try:

```bash
# Use CPU-only torch to reduce memory
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Advanced Usage

### Custom Python Environment

If you're using a virtual environment or custom Python installation:

```rust
let downloader = ModelDownloader::with_python_cmd(
    "./models_cache", 
    "/path/to/venv/bin/python3"
);
```

### Download Multiple Models

```bash
# Download multiple models for your application
for model in all-minilm-l6-v2 all-mpnet-base-v2 msmarco-minilm-l6; do
  python scripts/download_model.py \
    --model-id $model \
    --repository sentence-transformers/$model
done
```

## Performance Notes

- **First download**: Takes several minutes depending on model size and network speed
- **Subsequent runs**: Models are cached locally, instant access
- **ONNX conversion**: Adds 30-60 seconds for conversion on first download
- **Disk space**: Models range from 90MB (MiniLM) to 500MB+ (large models)

## Contributing

To add support for new model formats or improve conversion:

1. Edit `scripts/download_model.py`
2. Add fallback methods in `download_with_fallback()`
3. Test with various model architectures
4. Update this README with examples

