"use client";

import { useState, useEffect } from "react";
import Link from "next/link";
import { api, TrainingJobSummary } from "@/lib/api";

export default function JobsPage() {
  const [jobs, setJobs] = useState<TrainingJobSummary[]>([]);
  const [loading, setLoading] = useState(true);

  // In a real app, we'd have an API endpoint to list all jobs
  // For now, this is a placeholder
  useEffect(() => {
    // Placeholder - would fetch all jobs
    setLoading(false);
  }, []);

  return (
    <div className="max-w-5xl mx-auto">
      <div className="mb-8">
        <h1 className="text-4xl font-bold text-gray-900 mb-2">Training Jobs</h1>
        <p className="text-gray-600">
          View and monitor all finetuning jobs
        </p>
      </div>

      {loading ? (
        <div className="text-center py-12">
          <p className="text-gray-600">Loading jobs...</p>
        </div>
      ) : jobs.length === 0 ? (
        <div className="bg-white rounded-lg shadow-md p-12 text-center">
          <p className="text-gray-600 mb-4">No training jobs yet.</p>
          <Link
            href="/models"
            className="text-primary-600 hover:text-primary-700 font-medium"
          >
            Browse models to start finetuning →
          </Link>
        </div>
      ) : (
        <div className="space-y-4">
          {jobs.map(job => (
            <Link
              key={job.job_id}
              href={`/jobs/${job.job_id}`}
              className="block bg-white rounded-lg shadow-md p-6 hover:shadow-lg transition-shadow"
            >
              <div className="flex items-center justify-between">
                <div>
                  <p className="font-semibold text-gray-900">{job.job_id}</p>
                  <p className="text-sm text-gray-600 mt-1">
                    Started {new Date(job.created_at).toLocaleString()}
                  </p>
                </div>
                <div className="text-right">
                  <StatusBadge status={job.status} />
                  {job.final_loss && (
                    <p className="text-sm text-gray-600 mt-1">
                      Loss: {job.final_loss.toFixed(4)}
                    </p>
                  )}
                </div>
              </div>
            </Link>
          ))}
        </div>
      )}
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
    <span className={`px-3 py-1 rounded-full text-sm font-medium ${colors[status] || colors.queued}`}>
      {status}
    </span>
  );
}

