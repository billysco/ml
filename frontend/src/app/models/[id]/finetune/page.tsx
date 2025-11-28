"use client";

import { useState, useEffect } from "react";
import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import { api, ModelConfig, TrainingConfig } from "@/lib/api";

export default function FinetunePage() {
  const params = useParams();
  const router = useRouter();
  const modelId = params.id as string;
  
  const [model, setModel] = useState<ModelConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  const [config, setConfig] = useState<TrainingConfig>({
    model_id: modelId,
    batch_size: 32,
    epochs: 3,
    learning_rate: 0.00002,
    max_samples: undefined,
    validation_split: 0.1,
    freeze_transformer: false,
    early_stopping_patience: undefined,
  });

  useEffect(() => {
    loadModel();
  }, [modelId]);

  const loadModel = async () => {
    try {
      const data = await api.getModel(modelId);
      setModel(data.model);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);

    try {
      const response = await api.startTraining(config);
      router.push(`/jobs/${response.job_id}`);
    } catch (err: any) {
      setError(err.message);
      setSubmitting(false);
    }
  };

  if (loading) {
    return (
      <div className="flex justify-center items-center min-h-[400px]">
        <div className="text-lg text-gray-600">Loading...</div>
      </div>
    );
  }

  if (!model) {
    return (
      <div className="max-w-2xl mx-auto">
        <div className="bg-red-50 border border-red-200 rounded-lg p-4">
          <p className="text-red-800">Model not found</p>
        </div>
      </div>
    );
  }

  return (
    <div className="max-w-3xl mx-auto">
      <div className="mb-6">
        <Link href={`/models/${modelId}`} className="text-primary-600 hover:text-primary-700 text-sm">
          ← Back to {model.display_name}
        </Link>
      </div>

      <div className="bg-white rounded-lg shadow-md p-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">Configure Finetuning</h1>
        <p className="text-gray-600 mb-6">
          Set up training parameters for {model.display_name}
        </p>

        {error && (
          <div className="bg-red-50 border border-red-200 rounded-lg p-4 mb-6">
            <p className="text-red-800">{error}</p>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-6">
          <div className="grid md:grid-cols-2 gap-6">
            <FormField
              label="Batch Size"
              type="number"
              value={config.batch_size}
              onChange={(v) => setConfig({ ...config, batch_size: Number(v) })}
              min={1}
              max={256}
              help="Number of samples per training batch"
            />

            <FormField
              label="Epochs"
              type="number"
              value={config.epochs}
              onChange={(v) => setConfig({ ...config, epochs: Number(v) })}
              min={1}
              max={100}
              help="Number of complete passes through the dataset"
            />

            <FormField
              label="Learning Rate"
              type="number"
              value={config.learning_rate}
              onChange={(v) => setConfig({ ...config, learning_rate: Number(v) })}
              min={0.000001}
              max={0.01}
              step={0.000001}
              help="Step size for weight updates"
            />

            <FormField
              label="Validation Split"
              type="number"
              value={config.validation_split}
              onChange={(v) => setConfig({ ...config, validation_split: Number(v) })}
              min={0}
              max={0.5}
              step={0.05}
              help="Fraction of data for validation (0-0.5)"
            />

            <FormField
              label="Max Samples (optional)"
              type="number"
              value={config.max_samples || ""}
              onChange={(v) => setConfig({ ...config, max_samples: v ? Number(v) : undefined })}
              min={1}
              help="Limit training data (leave empty for all)"
            />

            <FormField
              label="Early Stopping Patience (optional)"
              type="number"
              value={config.early_stopping_patience || ""}
              onChange={(v) => setConfig({ ...config, early_stopping_patience: v ? Number(v) : undefined })}
              min={1}
              help="Stop after N epochs without improvement"
            />
          </div>

          <div className="flex items-center">
            <input
              type="checkbox"
              id="freeze_transformer"
              checked={config.freeze_transformer}
              onChange={(e) => setConfig({ ...config, freeze_transformer: e.target.checked })}
              className="w-4 h-4 text-primary-600 rounded focus:ring-primary-500"
            />
            <label htmlFor="freeze_transformer" className="ml-2 text-sm text-gray-700">
              Freeze transformer layers (train only the classification head - faster but less flexible)
            </label>
          </div>

          <div className="flex gap-4 pt-4">
            <button
              type="submit"
              disabled={submitting}
              className="flex-1 px-6 py-3 bg-primary-600 text-white rounded-lg hover:bg-primary-700 disabled:bg-gray-400 disabled:cursor-not-allowed transition-colors font-semibold"
            >
              {submitting ? "Starting..." : "Start Finetuning"}
            </button>
            <Link
              href={`/models/${modelId}`}
              className="px-6 py-3 bg-gray-200 text-gray-800 rounded-lg hover:bg-gray-300 transition-colors font-semibold"
            >
              Cancel
            </Link>
          </div>
        </form>
      </div>
    </div>
  );
}

function FormField({
  label,
  type,
  value,
  onChange,
  min,
  max,
  step,
  help,
}: {
  label: string;
  type: string;
  value: string | number;
  onChange: (value: string) => void;
  min?: number;
  max?: number;
  step?: number;
  help?: string;
}) {
  return (
    <div>
      <label className="block text-sm font-medium text-gray-700 mb-1">
        {label}
      </label>
      <input
        type={type}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        min={min}
        max={max}
        step={step}
        className="w-full px-3 py-2 border border-gray-300 rounded-md focus:outline-none focus:ring-2 focus:ring-primary-500"
      />
      {help && <p className="text-xs text-gray-500 mt-1">{help}</p>}
    </div>
  );
}

