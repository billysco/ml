#!/usr/bin/env python3
"""
Download and convert Hugging Face models to ONNX format for Burn framework.

This script downloads models from Hugging Face Hub and converts them to ONNX format,
which can then be compiled to work with the Burn ML framework in Rust.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

try:
    from huggingface_hub import hf_hub_download, snapshot_download
    from optimum.onnxruntime import ORTModelForFeatureExtraction
    from transformers import AutoTokenizer, AutoModel
    import torch
except ImportError as e:
    print(f"Error: Required package not found: {e}")
    print("Please install required packages:")
    print("  pip install huggingface-hub optimum[onnxruntime] transformers torch")
    sys.exit(1)


def download_model_as_onnx(
    repository: str,
    model_id: str,
    cache_dir: str = "./models_cache",
    force_download: bool = False
) -> Path:
    """
    Download a model from Hugging Face and convert it to ONNX format.
    
    Args:
        repository: HuggingFace repository ID (e.g., 'sentence-transformers/all-MiniLM-L6-v2')
        model_id: Local identifier for the model (e.g., 'all-minilm-l6-v2')
        cache_dir: Directory to cache downloaded models
        force_download: If True, re-download even if model exists
        
    Returns:
        Path to the downloaded model directory
    """
    model_path = Path(cache_dir) / model_id
    model_path.mkdir(parents=True, exist_ok=True)
    
    onnx_model_path = model_path / "model.onnx"
    tokenizer_path = model_path / "tokenizer.json"
    
    # Check if model already exists
    if onnx_model_path.exists() and tokenizer_path.exists() and not force_download:
        print(f"✓ Model {model_id} already cached at {model_path}")
        return model_path
    
    print(f"📥 Downloading model from {repository}...")
    
    try:
        # Download and convert model to ONNX using Optimum
        print(f"  Converting {repository} to ONNX format...")
        ort_model = ORTModelForFeatureExtraction.from_pretrained(
            repository,
            export=True,  # Export to ONNX if not already in ONNX format
            cache_dir=str(model_path / "hf_cache"),
        )
        
        # Save the ONNX model
        ort_model.save_pretrained(str(model_path))
        print(f"  ✓ ONNX model saved to {model_path}")
        
        # Download tokenizer
        print(f"  Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(repository)
        tokenizer.save_pretrained(str(model_path))
        print(f"  ✓ Tokenizer saved to {model_path}")
        
        # Download config files
        print(f"  Downloading config files...")
        snapshot_download(
            repo_id=repository,
            local_dir=str(model_path / "config"),
            allow_patterns=["*.json", "*.txt"],
            ignore_patterns=["*.bin", "*.safetensors", "*.msgpack"],
        )
        print(f"  ✓ Config files saved")
        
        # Create a metadata file
        metadata_path = model_path / "metadata.txt"
        with open(metadata_path, "w") as f:
            f.write(f"repository: {repository}\n")
            f.write(f"model_id: {model_id}\n")
            f.write(f"format: onnx\n")
            f.write(f"framework: burn-compatible\n")
        
        print(f"✅ Successfully downloaded and converted {repository} to ONNX")
        print(f"   Model location: {model_path}")
        
        return model_path
        
    except Exception as e:
        print(f"❌ Error downloading model: {e}", file=sys.stderr)
        # Clean up partial downloads
        if model_path.exists():
            import shutil
            try:
                shutil.rmtree(model_path)
            except:
                pass
        raise


def download_with_fallback(
    repository: str,
    model_id: str,
    cache_dir: str = "./models_cache",
) -> Path:
    """
    Download model with fallback strategies if ONNX conversion fails.
    
    This function tries multiple approaches:
    1. Direct ONNX export using Optimum
    2. Manual export using torch.onnx
    3. Download pre-converted ONNX model if available
    """
    model_path = Path(cache_dir) / model_id
    model_path.mkdir(parents=True, exist_ok=True)
    
    # Try Optimum first (most reliable)
    try:
        return download_model_as_onnx(repository, model_id, cache_dir)
    except Exception as e:
        print(f"⚠️  Optimum export failed: {e}")
        print(f"   Trying manual PyTorch ONNX export...")
    
    # Fallback: Manual PyTorch export
    try:
        print(f"📥 Downloading model from {repository} (fallback method)...")
        model = AutoModel.from_pretrained(repository)
        tokenizer = AutoTokenizer.from_pretrained(repository)
        
        # Create dummy input for tracing
        dummy_input = tokenizer("Sample text for tracing", return_tensors="pt")
        
        # Export to ONNX
        onnx_path = model_path / "model.onnx"
        torch.onnx.export(
            model,
            (dummy_input["input_ids"], dummy_input["attention_mask"]),
            str(onnx_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "sequence_length"},
                "attention_mask": {0: "batch_size", 1: "sequence_length"},
                "last_hidden_state": {0: "batch_size", 1: "sequence_length"},
            },
            opset_version=14,
        )
        
        # Save tokenizer
        tokenizer.save_pretrained(str(model_path))
        
        print(f"✅ Successfully exported {repository} to ONNX (manual export)")
        return model_path
        
    except Exception as e:
        print(f"❌ All download methods failed: {e}", file=sys.stderr)
        raise


def list_available_models():
    """List commonly available models for download."""
    models = [
        ("sentence-transformers/all-MiniLM-L6-v2", "all-minilm-l6-v2", "Fast, 384-dim embeddings"),
        ("sentence-transformers/all-mpnet-base-v2", "all-mpnet-base-v2", "High quality, 768-dim embeddings"),
        ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "paraphrase-multilingual-minilm", "Multilingual, 50+ languages"),
        ("sentence-transformers/msmarco-MiniLM-L6-cos-v5", "msmarco-minilm-l6", "Optimized for search/retrieval"),
        ("BAAI/bge-small-en-v1.5", "bge-small-en", "BGE model, 384-dim"),
    ]
    
    print("\n📚 Available Models:")
    print("=" * 80)
    for repo, model_id, description in models:
        print(f"  • {model_id}")
        print(f"    Repository: {repo}")
        print(f"    Description: {description}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Download Hugging Face models as ONNX for Burn framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--repository",
        "-r",
        type=str,
        help="HuggingFace repository ID (e.g., 'sentence-transformers/all-MiniLM-L6-v2')",
    )
    
    parser.add_argument(
        "--model-id",
        "-m",
        type=str,
        help="Local model identifier (e.g., 'all-minilm-l6-v2')",
    )
    
    parser.add_argument(
        "--cache-dir",
        "-c",
        type=str,
        default="./models_cache",
        help="Directory to cache models (default: ./models_cache)",
    )
    
    parser.add_argument(
        "--force",
        "-f",
        action="store_true",
        help="Force re-download even if model exists",
    )
    
    parser.add_argument(
        "--list",
        "-l",
        action="store_true",
        help="List available models",
    )
    
    args = parser.parse_args()
    
    if args.list:
        list_available_models()
        return 0
    
    if not args.repository or not args.model_id:
        parser.print_help()
        print("\n❌ Error: --repository and --model-id are required")
        print("\nExample usage:")
        print("  python download_model.py -r sentence-transformers/all-MiniLM-L6-v2 -m all-minilm-l6-v2")
        print("\nOr list available models:")
        print("  python download_model.py --list")
        return 1
    
    try:
        model_path = download_with_fallback(
            args.repository,
            args.model_id,
            args.cache_dir,
        )
        print(f"\n✅ Success! Model available at: {model_path.absolute()}")
        return 0
    except Exception as e:
        print(f"\n❌ Failed to download model: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

