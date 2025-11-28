/// Example: Download models from Hugging Face as ONNX
/// 
/// This example demonstrates how to download models from Hugging Face Hub
/// and convert them to ONNX format for use with Burn.
/// 
/// Setup:
/// 1. Install Python dependencies: pip install -r requirements.txt
/// 2. Run this example: cargo run --example download_models

use core_ml::download::ModelDownloader;
use core_ml::model_garden::get_model_garden;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Initialize logging
    tracing_subscriber::fmt::init();
    
    println!("\n🚀 Model Download Example\n");
    println!("This example downloads models from Hugging Face and converts them to ONNX format.");
    println!("=" .repeat(80));
    
    // Create a model downloader
    let downloader = ModelDownloader::default();
    
    // Get the model garden to see available models
    let garden = get_model_garden();
    
    println!("\n📚 Available models in garden:");
    for model in garden.list_models() {
        println!("  • {} ({})", model.display_name, model.id);
        println!("    Repository: {}", model.repository);
        println!("    Dimensions: {}, Parameters: {:.1}M", 
                 model.embedding_dim, model.parameter_count_millions);
        println!();
    }
    
    // Download a specific model
    println!("\n📥 Downloading sample model: all-MiniLM-L6-v2");
    println!("-" .repeat(80));
    
    let model = garden.get_model("all-minilm-l6-v2")
        .expect("Model not found in garden");
    
    match downloader.download_model(&model.repository, &model.id).await {
        Ok(model_path) => {
            println!("\n✅ Successfully downloaded model!");
            println!("   Location: {:?}", model_path);
            
            // Try to load the tokenizer
            match downloader.get_tokenizer(&model.id).await {
                Ok(tokenizer) => {
                    println!("\n🔤 Tokenizer loaded successfully");
                    
                    // Test tokenization
                    let text = "Hello, this is a test sentence.";
                    let encoding = tokenizer.encode(text, false)
                        .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
                    
                    println!("   Sample text: \"{}\"", text);
                    println!("   Token count: {}", encoding.get_ids().len());
                    println!("   Token IDs: {:?}", &encoding.get_ids()[..encoding.get_ids().len().min(10)]);
                }
                Err(e) => {
                    println!("\n⚠️  Could not load tokenizer: {}", e);
                }
            }
            
            // Get ONNX path
            match downloader.get_onnx_path(&model.id).await {
                Ok(onnx_path) => {
                    println!("\n📦 ONNX model available at: {:?}", onnx_path);
                    
                    // Get file size
                    if let Ok(metadata) = tokio::fs::metadata(&onnx_path).await {
                        let size_mb = metadata.len() as f64 / 1024.0 / 1024.0;
                        println!("   File size: {:.2} MB", size_mb);
                    }
                }
                Err(e) => {
                    println!("\n⚠️  ONNX model not found: {}", e);
                }
            }
        }
        Err(e) => {
            eprintln!("\n❌ Failed to download model: {}", e);
            eprintln!("\nMake sure you have:");
            eprintln!("  1. Python 3 installed");
            eprintln!("  2. Installed dependencies: pip install -r requirements.txt");
            eprintln!("  3. Internet connection for downloading from Hugging Face");
            return Err(e);
        }
    }
    
    println!("\n" . repeat(2));
    println!("=" .repeat(80));
    println!("✨ Example complete!");
    println!("\nNext steps:");
    println!("  • Use the ONNX model with Burn framework");
    println!("  • Apply quantization for smaller model sizes");
    println!("  • Fine-tune the model on your custom dataset");
    println!("  • Deploy for inference");
    
    Ok(())
}

