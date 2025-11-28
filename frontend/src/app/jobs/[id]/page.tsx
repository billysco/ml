"use client";

import { useState, useEffect } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { api, TrainingJobDetail, TrainingEvent } from "@/lib/api";

export default function JobDetailPage() {
  const params = useParams();
  const jobId = params.id as string;
  
  const [job, setJob] = useState<TrainingJobDetail | null>(null);
  const [events, setEvents] = useState<TrainingEvent[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadJob();
    const interval = setInterval(loadJob, 3000); // Poll every 3 seconds
    return () => clearInterval(interval);
  }, [jobId]);

  const loadJob = async () => {
    try {
      const [jobData, eventsData] = await Promise.all([
        api.getTrainingJob(jobId),
        api.getTrainingEvents(jobId),
      ]);
      setJob(jobData);
      setEvents(eventsData);
      setError(null);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="flex justify-center items-center min-h-[400px]">
        <div className="text-lg text-gray-600">Loading job details...</div>
      </div>
    );
  }

  if (error || !job) {
    return (
      <div className="max-w-2xl mx-auto">
        <div className="bg-red-50 border border-red-200 rounded-lg p-4">
          <p className="text-red-800">Error loading job: {error}</p>
        </div>
      </div>
    );
  }

  const isRunning = job.status === "running";
  const isTerminal = ["completed", "failed", "canceled"].includes(job.status);

  return (
    <div className="max-w-5xl mx-auto">
      <div className="mb-6">
        <Link href="/jobs" className="text-primary-600 hover:text-primary-700 text-sm">
          ← Back to Jobs
        </Link>
      </div>

      <div className="bg-white rounded-lg shadow-md p-8 mb-6">
        <div className="flex items-start justify-between mb-6">
          <div>
            <h1 className="text-3xl font-bold text-gray-900 mb-2">Training Job</h1>
            <p className="text-gray-600 font-mono">{job.job_id}</p>
          </div>
          <StatusBadge status={job.status} />
        </div>

        <div className="grid md:grid-cols-2 gap-6 mb-6">
          <InfoItem label="Model" value={job.model_id} />
          <InfoItem label="Created" value={new Date(job.created_at).toLocaleString()} />
          {job.started_at && (
            <InfoItem label="Started" value={new Date(job.started_at).toLocaleString()} />
          )}
          {job.completed_at && (
            <InfoItem label="Completed" value={new Date(job.completed_at).toLocaleString()} />
          )}
        </div>

        {/* Progress */}
        {isRunning && (
          <div className="mb-6">
            <h3 className="text-lg font-semibold text-gray-900 mb-3">Progress</h3>
            <div className="space-y-3">
              <ProgressBar
                label="Epoch"
                current={job.progress.current_epoch}
                total={job.progress.total_epochs}
              />
              <div className="grid grid-cols-3 gap-4 mt-4">
                {job.progress.current_loss !== undefined && (
                  <MetricBox label="Current Loss" value={job.progress.current_loss.toFixed(4)} />
                )}
                {job.progress.validation_loss !== undefined && (
                  <MetricBox label="Val Loss" value={job.progress.validation_loss.toFixed(4)} />
                )}
                <MetricBox label="Examples" value={job.progress.examples_seen.toLocaleString()} />
              </div>
            </div>
          </div>
        )}

        {/* Configuration */}
        <div>
          <h3 className="text-lg font-semibold text-gray-900 mb-3">Configuration</h3>
          <div className="grid md:grid-cols-3 gap-4">
            <InfoItem label="Batch Size" value={job.config.batch_size} />
            <InfoItem label="Epochs" value={job.config.epochs} />
            <InfoItem label="Learning Rate" value={job.config.learning_rate.toExponential(2)} />
            <InfoItem label="Validation Split" value={`${(job.config.validation_split * 100).toFixed(0)}%`} />
            <InfoItem label="Freeze Transformer" value={job.config.freeze_transformer ? "Yes" : "No"} />
            {job.config.max_samples && (
              <InfoItem label="Max Samples" value={job.config.max_samples} />
            )}
          </div>
        </div>

        {job.error_message && (
          <div className="mt-6 bg-red-50 border border-red-200 rounded-lg p-4">
            <h4 className="text-sm font-semibold text-red-800 mb-1">Error</h4>
            <p className="text-sm text-red-700">{job.error_message}</p>
          </div>
        )}
      </div>

      {/* Events Log */}
      <div className="bg-white rounded-lg shadow-md p-8">
        <h2 className="text-2xl font-bold text-gray-900 mb-4">Events</h2>
        {events.length === 0 ? (
          <p className="text-gray-600">No events yet.</p>
        ) : (
          <div className="space-y-2">
            {events.map((event, idx) => (
              <div key={idx} className="border-l-4 border-gray-300 pl-4 py-2">
                <div className="flex items-start justify-between">
                  <div className="flex-1">
                    <p className="text-sm text-gray-900">{event.message}</p>
                    <p className="text-xs text-gray-500 mt-1">
                      {new Date(event.timestamp).toLocaleString()}
                    </p>
                  </div>
                  <EventTypeBadge type={event.event_type} />
                </div>
              </div>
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
    <span className={`px-4 py-2 rounded-lg text-sm font-semibold ${colors[status] || colors.queued}`}>
      {status.toUpperCase()}
    </span>
  );
}

function EventTypeBadge({ type }: { type: string }) {
  const colors: Record<string, string> = {
    info: "bg-blue-100 text-blue-800",
    progress: "bg-purple-100 text-purple-800",
    warning: "bg-yellow-100 text-yellow-800",
    error: "bg-red-100 text-red-800",
    metric: "bg-green-100 text-green-800",
  };

  return (
    <span className={`px-2 py-1 rounded text-xs font-medium ${colors[type] || colors.info}`}>
      {type}
    </span>
  );
}

function InfoItem({ label, value }: { label: string; value: string | number }) {
  return (
    <div>
      <p className="text-sm text-gray-600">{label}</p>
      <p className="text-gray-900 font-medium">{value}</p>
    </div>
  );
}

function ProgressBar({ label, current, total }: { label: string; current: number; total: number }) {
  const percent = total > 0 ? (current / total) * 100 : 0;
  
  return (
    <div>
      <div className="flex justify-between text-sm mb-1">
        <span className="text-gray-700">{label}</span>
        <span className="text-gray-900 font-medium">{current} / {total}</span>
      </div>
      <div className="w-full bg-gray-200 rounded-full h-2">
        <div
          className="bg-primary-600 h-2 rounded-full transition-all"
          style={{ width: `${percent}%` }}
        />
      </div>
    </div>
  );
}

function MetricBox({ label, value }: { label: string; value: string }) {
  return (
    <div className="bg-gray-50 rounded-lg p-3">
      <p className="text-xs text-gray-600 mb-1">{label}</p>
      <p className="text-lg font-semibold text-gray-900">{value}</p>
    </div>
  );
}

