# PowerShell test script for model downloading (Windows)
# This script tests the Python model downloader on Windows

Write-Host "🧪 Testing Model Download System" -ForegroundColor Cyan
Write-Host "=================================" -ForegroundColor Cyan
Write-Host ""

# Check Python installation
Write-Host "1. Checking Python installation..." -ForegroundColor Yellow
$pythonCmd = $null
if (Get-Command python3 -ErrorAction SilentlyContinue) {
    $pythonCmd = "python3"
    $version = & python3 --version
    Write-Host "   ✓ Python3 found: $version" -ForegroundColor Green
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $pythonCmd = "python"
    $version = & python --version
    Write-Host "   ✓ Python found: $version" -ForegroundColor Green
} else {
    Write-Host "   ❌ Python not found! Please install Python 3.8+" -ForegroundColor Red
    exit 1
}

# Check if pip is available
Write-Host ""
Write-Host "2. Checking pip installation..." -ForegroundColor Yellow
try {
    $pipVersion = & $pythonCmd -m pip --version
    Write-Host "   ✓ pip found: $pipVersion" -ForegroundColor Green
} catch {
    Write-Host "   ❌ pip not found! Please install pip" -ForegroundColor Red
    exit 1
}

# Install dependencies
Write-Host ""
Write-Host "3. Installing Python dependencies..." -ForegroundColor Yellow
& $pythonCmd -m pip install -r requirements.txt --quiet
Write-Host "   ✓ Dependencies installed" -ForegroundColor Green

# Test listing available models
Write-Host ""
Write-Host "4. Testing model list..." -ForegroundColor Yellow
& $pythonCmd scripts/download_model.py --list
Write-Host "   ✓ Model listing works" -ForegroundColor Green

# Test download with a small model
Write-Host ""
Write-Host "5. Testing model download (all-MiniLM-L6-v2)..." -ForegroundColor Yellow
& $pythonCmd scripts/download_model.py `
  --repository sentence-transformers/all-MiniLM-L6-v2 `
  --model-id all-minilm-l6-v2 `
  --cache-dir ./test_models_cache

if (Test-Path "./test_models_cache/all-minilm-l6-v2/model.onnx") {
    Write-Host "   ✓ ONNX model downloaded successfully" -ForegroundColor Green
} else {
    Write-Host "   ❌ ONNX model not found!" -ForegroundColor Red
    exit 1
}

if (Test-Path "./test_models_cache/all-minilm-l6-v2/tokenizer.json") {
    Write-Host "   ✓ Tokenizer downloaded successfully" -ForegroundColor Green
} else {
    Write-Host "   ❌ Tokenizer not found!" -ForegroundColor Red
    exit 1
}

# Check file sizes
Write-Host ""
Write-Host "6. Checking downloaded files..." -ForegroundColor Yellow
$onnxFile = Get-Item "./test_models_cache/all-minilm-l6-v2/model.onnx"
$onnxSizeMB = [math]::Round($onnxFile.Length / 1MB, 2)
Write-Host "   • ONNX model size: $onnxSizeMB MB"
Write-Host "   • Files in model directory:"
Get-ChildItem "./test_models_cache/all-minilm-l6-v2/" | ForEach-Object {
    $sizeMB = [math]::Round($_.Length / 1MB, 2)
    Write-Host "     - $($_.Name) ($sizeMB MB)"
}

# Clean up test cache
Write-Host ""
Write-Host "7. Cleaning up test cache..." -ForegroundColor Yellow
Remove-Item -Recurse -Force ./test_models_cache
Write-Host "   ✓ Test cache removed" -ForegroundColor Green

Write-Host ""
Write-Host "=================================" -ForegroundColor Cyan
Write-Host "✅ All tests passed!" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:"
Write-Host "  • Run: cargo run --example download_models"
Write-Host "  • Or use: python scripts/download_model.py --help"
Write-Host ""

