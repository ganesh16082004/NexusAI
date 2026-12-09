"use client";

import { useState } from "react";
import { runEvals, EvalMetrics } from "@/lib/api";

export default function EvalsPage() {
  const [loading, setLoading] = useState(false);
  const [metrics, setMetrics] = useState<EvalMetrics | null>(null);
  const [error, setError] = useState("");

  const handleRun = async () => {
    setLoading(true);
    setError("");
    try {
      const result = await runEvals();
      setMetrics(result.metrics);
    } catch (e: any) {
      setError(e.message || "Evaluation failed");
    } finally {
      setLoading(false);
    }
  };

  const metricCards = metrics
    ? [
        { label: "Examples", value: metrics.num_examples, unit: "" },
        { label: "Retrieval Hit Rate", value: (metrics.retrieval_hit_rate * 100).toFixed(1), unit: "%" },
        { label: "Avg Relevance", value: (metrics.average_relevance_score * 100).toFixed(1), unit: "%" },
        { label: "Avg Combined Score", value: metrics.average_combined_score.toFixed(3), unit: "" },
        { label: "Citation Coverage", value: (metrics.citation_coverage * 100).toFixed(1), unit: "%" },
        { label: "Faithfulness", value: (metrics.faithfulness_score * 100).toFixed(1), unit: "%" },
        { label: "Avg Latency", value: metrics.average_latency_ms.toFixed(0), unit: "ms" },
      ]
    : [];

  return (
    <div>
      <h1 className="text-2xl font-bold mb-6">Evaluation</h1>

      <div className="bg-white rounded-xl border border-gray-200 p-6 mb-6">
        <p className="text-gray-600 text-sm mb-4">
          Run the evaluation suite to measure retrieval relevance, answer faithfulness, citation coverage, and latency.
        </p>
        <button
          onClick={handleRun}
          disabled={loading}
          className="px-6 py-2.5 bg-brand-600 text-white rounded-lg text-sm font-medium hover:bg-brand-700 disabled:opacity-50 transition-colors"
        >
          {loading ? "Running..." : "Run Evaluation"}
        </button>
        {error && <p className="mt-4 text-sm text-red-600">{error}</p>}
      </div>

      {metrics && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {metricCards.map((card) => (
            <div key={card.label} className="bg-white rounded-xl border border-gray-200 p-5">
              <p className="text-xs text-gray-500 uppercase tracking-wide mb-1">{card.label}</p>
              <p className="text-2xl font-bold text-gray-900">
                {card.value}
                <span className="text-sm font-normal text-gray-400 ml-1">{card.unit}</span>
              </p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
