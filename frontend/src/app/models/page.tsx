"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { api, ModelConfig } from "@/lib/api";

export default function ModelsPage() {
  const [models, setModels] = useState<ModelConfig[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedTags, setSelectedTags] = useState<string[]>([]);

  useEffect(() => {
    loadModels();
  }, []);

  const loadModels = async () => {
    try {
      const data = await api.getModels();
      setModels(data.models);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const allTags = Array.from(new Set(models.flatMap(m => m.tags)));
  
  const filteredModels = selectedTags.length === 0
    ? models
    : models.filter(m => selectedTags.some(tag => m.tags.includes(tag)));

  const toggleTag = (tag: string) => {
    setSelectedTags(prev =>
      prev.includes(tag) ? prev.filter(t => t !== tag) : [...prev, tag]
    );
  };

  if (loading) {
    return (
      <div className="flex justify-center items-center min-h-[400px]">
        <div className="text-lg text-gray-600">Loading models...</div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="max-w-2xl mx-auto">
        <div className="bg-red-50 border border-red-200 rounded-lg p-4">
          <p className="text-red-800">Error loading models: {error}</p>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-7xl mx-auto">
      <div className="mb-8">
        <h1 className="text-4xl font-bold text-gray-900 mb-2">Model Garden</h1>
        <p className="text-gray-600">
          Browse and select embedding models for finetuning
        </p>
      </div>

      {/* Tag filters */}
      {allTags.length > 0 && (
        <div className="mb-6">
          <p className="text-sm font-medium text-gray-700 mb-2">Filter by tags:</p>
          <div className="flex flex-wrap gap-2">
            {allTags.map(tag => (
              <button
                key={tag}
                onClick={() => toggleTag(tag)}
                className={`px-3 py-1 rounded-full text-sm font-medium transition-colors ${
                  selectedTags.includes(tag)
                    ? "bg-primary-600 text-white"
                    : "bg-gray-200 text-gray-700 hover:bg-gray-300"
                }`}
              >
                {tag}
              </button>
            ))}
            {selectedTags.length > 0 && (
              <button
                onClick={() => setSelectedTags([])}
                className="px-3 py-1 text-sm text-gray-600 hover:text-gray-900"
              >
                Clear filters
              </button>
            )}
          </div>
        </div>
      )}

      {/* Model grid */}
      <div className="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
        {filteredModels.map(model => (
          <ModelCard key={model.id} model={model} />
        ))}
      </div>

      {filteredModels.length === 0 && (
        <div className="text-center py-12">
          <p className="text-gray-600">No models match the selected filters.</p>
        </div>
      )}
    </div>
  );
}

function ModelCard({ model }: { model: ModelConfig }) {
  return (
    <Link
      href={`/models/${model.id}`}
      className="block bg-white rounded-lg shadow-md hover:shadow-lg transition-shadow p-6"
    >
      <div className="flex items-start justify-between mb-3">
        <h3 className="text-xl font-semibold text-gray-900">{model.display_name}</h3>
        {model.finetuning_supported && (
          <span className="px-2 py-1 bg-green-100 text-green-800 text-xs font-medium rounded">
            Finetune Ready
          </span>
        )}
      </div>
      
      <p className="text-sm text-gray-600 mb-4">{model.provider}</p>
      
      <div className="space-y-2 mb-4">
        <InfoRow label="Dimension" value={model.embedding_dim} />
        <InfoRow label="Parameters" value={`${model.parameter_count_millions.toFixed(1)}M`} />
        <InfoRow label="Size (FP32)" value={`${model.size_fp32_mb.toFixed(0)} MB`} />
      </div>
      
      <p className="text-sm text-gray-700 mb-4 line-clamp-2">{model.intended_use}</p>
      
      <div className="flex flex-wrap gap-1">
        {model.tags.slice(0, 3).map(tag => (
          <span
            key={tag}
            className="px-2 py-1 bg-gray-100 text-gray-700 text-xs rounded"
          >
            {tag}
          </span>
        ))}
        {model.tags.length > 3 && (
          <span className="px-2 py-1 text-gray-500 text-xs">
            +{model.tags.length - 3}
          </span>
        )}
      </div>
    </Link>
  );
}

function InfoRow({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="flex justify-between text-sm">
      <span className="text-gray-600">{label}:</span>
      <span className="font-medium text-gray-900">{value}</span>
    </div>
  );
}

