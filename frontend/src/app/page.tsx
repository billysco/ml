import Link from "next/link";

export default function Home() {
  return (
    <div className="max-w-4xl mx-auto">
      <div className="text-center py-16">
        <h1 className="text-5xl font-bold text-gray-900 mb-4">
          Embedding Finetuning Platform
        </h1>
        <p className="text-xl text-gray-600 mb-8">
          Production-grade LLM and embedding model finetuning with automatic quantization
        </p>
        
        <div className="flex gap-4 justify-center">
          <Link
            href="/models"
            className="px-6 py-3 bg-primary-600 text-white rounded-lg hover:bg-primary-700 transition-colors font-semibold"
          >
            Browse Model Garden
          </Link>
          <Link
            href="/jobs"
            className="px-6 py-3 bg-gray-200 text-gray-800 rounded-lg hover:bg-gray-300 transition-colors font-semibold"
          >
            View Training Jobs
          </Link>
        </div>
      </div>
      
      <div className="grid md:grid-cols-3 gap-6 mt-12">
        <FeatureCard
          title="Curated Models"
          description="Choose from a selection of high-quality embedding models optimized for different use cases."
          icon="🎯"
        />
        <FeatureCard
          title="Auto Quantization"
          description="Automatically find the smallest quantized model that meets your quality requirements."
          icon="⚡"
        />
        <FeatureCard
          title="Easy Deployment"
          description="Download optimized models ready for production deployment with comprehensive metadata."
          icon="🚀"
        />
      </div>
    </div>
  );
}

function FeatureCard({ title, description, icon }: { title: string; description: string; icon: string }) {
  return (
    <div className="bg-white p-6 rounded-lg shadow-md">
      <div className="text-4xl mb-3">{icon}</div>
      <h3 className="text-xl font-semibold mb-2">{title}</h3>
      <p className="text-gray-600">{description}</p>
    </div>
  );
}

