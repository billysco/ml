#!/bin/bash
# Test script for model downloading
# This script tests the Python model downloader

set -e

echo "🧪 Testing Model Download System"
echo "================================="
echo ""

# Check Python installation
echo "1. Checking Python installation..."
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
    echo "   ✓ Python3 found: $(python3 --version)"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
    echo "   ✓ Python found: $(python --version)"
else
    echo "   ❌ Python not found! Please install Python 3.8+"
    exit 1
fi

# Check if pip is available
echo ""
echo "2. Checking pip installation..."
if $PYTHON_CMD -m pip --version &> /dev/null; then
    echo "   ✓ pip found: $($PYTHON_CMD -m pip --version)"
else
    echo "   ❌ pip not found! Please install pip"
    exit 1
fi

# Install dependencies
echo ""
echo "3. Installing Python dependencies..."
$PYTHON_CMD -m pip install -r requirements.txt --quiet
echo "   ✓ Dependencies installed"

# Test listing available models
echo ""
echo "4. Testing model list..."
$PYTHON_CMD scripts/download_model.py --list
echo "   ✓ Model listing works"

# Test download with a small model
echo ""
echo "5. Testing model download (all-MiniLM-L6-v2)..."
$PYTHON_CMD scripts/download_model.py \
  --repository sentence-transformers/all-MiniLM-L6-v2 \
  --model-id all-minilm-l6-v2 \
  --cache-dir ./test_models_cache

if [ -f "./test_models_cache/all-minilm-l6-v2/model.onnx" ]; then
    echo "   ✓ ONNX model downloaded successfully"
else
    echo "   ❌ ONNX model not found!"
    exit 1
fi

if [ -f "./test_models_cache/all-minilm-l6-v2/tokenizer.json" ]; then
    echo "   ✓ Tokenizer downloaded successfully"
else
    echo "   ❌ Tokenizer not found!"
    exit 1
fi

# Check file sizes
echo ""
echo "6. Checking downloaded files..."
ONNX_SIZE=$(du -h "./test_models_cache/all-minilm-l6-v2/model.onnx" | cut -f1)
echo "   • ONNX model size: $ONNX_SIZE"
echo "   • Files in model directory:"
ls -lh "./test_models_cache/all-minilm-l6-v2/" | grep -v "^d" | awk '{print "     -", $9, "(" $5 ")"}'

# Clean up test cache
echo ""
echo "7. Cleaning up test cache..."
rm -rf ./test_models_cache
echo "   ✓ Test cache removed"

echo ""
echo "================================="
echo "✅ All tests passed!"
echo ""
echo "Next steps:"
echo "  • Run: cargo run --example download_models"
echo "  • Or use: python scripts/download_model.py --help"
echo ""

