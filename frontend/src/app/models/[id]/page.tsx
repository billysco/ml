"use client";

import { useState, useEffect } from "react";
import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import { api, ModelDetailResponse } from "@/lib/api";

export default function ModelDetailPage() {
  const params = useParams();
  const router = useRouter();
  const modelId = params.id as string;
  
  const [data, setData] = useState<ModelDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadModel();
  }, [modelId]);

  const loadModel = async () => {
    try {
      const modelData = await api.getModel(modelId);
      setData(modelData);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex justify-center items-center min-h-[400px]">
        <div className="text-lg text-gray-600">Loading model details...</div>
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="max-w-2xl mx-auto">
        <div className="bg-red-50 border border-red-200 rounded-lg p-4">
          <p className="text-red-800">Error loading model: {error}</p>
        </div>
      </div>
    );
  }

  const { model, training_runs } = data;

  return (
    <div className="max-w-5xl mx-auto">
      <div className="mb-6">
        <Link href="/models" className="text-primary-600 hover:text-primary-700 text-sm">
          ← Back to Model Garden
        </Link>
      </div>

      <div className="bg-white rounded-lg shadow-md p-8 mb-6">
        <div className="flex items-start justify-between mb-6">
          <div>
            <h1 className="text-3xl font-bold text-gray-900 mb-2">{model.display_name}</h1>
            <p className="text-gray-600">{model.repository}</p>
          </div>
          {model.finetuning_supported && (
            <Link
              href={`/models/${model.id}/finetune`}
              className="px-6 py-3 bg-primary-600 text-white rounded-lg hover:bg-primary-700 transition-colors font-semibold"
            >
              Start Finetuning
            </Link>
          )}
        </div>

        <div className="grid md:grid-cols-2 gap-6 mb-6">
          <div>
            <h3 className="text-sm font-medium text-gray-500 mb-2">Provider</h3>
            <p className="text-gray-900">{model.provider}</p>
          </div>
          <div>
            <h3 className="text-sm font-medium text-gray-500 mb-2">Architecture</h3>
            <p className="text-gray-900">{model.architecture}</p>
          </div>
          <div>
            <h3 className="text-sm font-medium text-gray-500 mb-2">Embedding Dimension</h3>
            <p className="text-gray-900">{model.embedding_dim}</p>
          </div>
          <div>
            <h3 className="text-sm font-medium text-gray-500 mb-2">Parameters</h3>
            <p className="text-gray-900">{model.parameter_count_millions.toFixed(1)}M</p>
          </div>
          <div>
            <h3 className="text-sm font-medium text-gray-500 mb-2">Size (FP32)</h3>
            <p className="text-gray-900">{model.size_fp32_mb.toFixed(0)} MB</p>
          </div>
        </div>

        <div className="mb-6">
          <h3 className="text-sm font-medium text-gray-500 mb-2">Intended Use</h3>
          <p className="text-gray-700">{model.intended_use}</p>
        </div>

        <div>
          <h3 className="text-sm font-medium text-gray-500 mb-2">Tags</h3>
          <div className="flex flex-wrap gap-2">
            {model.tags.map(tag => (
              <span
                key={tag}
                className="px-3 py-1 bg-gray-100 text-gray-700 text-sm rounded-full"
              >
                {tag}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* Training Runs */}
      <div className="bg-white rounded-lg shadow-md p-8">
        <h2 className="text-2xl font-bold text-gray-900 mb-4">Training Runs</h2>
        
        {training_runs.length === 0 ? (
          <p className="text-gray-600">No training runs yet for this model.</p>
        ) : (
          <div className="space-y-3">
            {training_runs.map(run => (
              <Link
                key={run.job_id}
                href={`/jobs/${run.job_id}`}
                className="block border border-gray-200 rounded-lg p-4 hover:border-primary-300 hover:bg-primary-50 transition-colors"
              >
                <div className="flex items-center justify-between">
                  <div>
                    <p className="font-medium text-gray-900">{run.job_id}</p>
                    <p className="text-sm text-gray-600">
                      Started {new Date(run.created_at).toLocaleString()}
                    </p>
                  </div>
                  <div className="text-right">
                    <StatusBadge status={run.status} />
                    {run.final_loss && (
                      <p className="text-sm text-gray-600 mt-1">
                        Loss: {run.final_loss.toFixed(4)}
                      </p>
                    )}
                  </div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function StatusBadge({ status }: { status: string }) {
  const colors: Record<string, string> = {
    queued: "bg-gray-100 text-gray-800",
    running: "bg-blue-100 text-blue-800",
    completed: "bg-green-100 text-green-800",
    failed: "bg-red-100 text-red-800",
    canceled: "bg-yellow-100 text-yellow-800",
  };

  return (
    <span className={`px-2 py-1 rounded text-xs font-medium ${colors[status] || colors.queued}`}>
      {status}
    </span>
  );
}

