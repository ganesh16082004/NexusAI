"use client";

import { useState } from "react";
import { uploadDocument, processDocument, type ChunkingStrategy } from "@/lib/api";

export default function UploadPage() {
  const [strategy, setStrategy] = useState<ChunkingStrategy>("recursive");
  const [size, setSize] = useState(1000);
  const [overlap, setOverlap] = useState(200);
  const [threshold, setThreshold] = useState(0.65);
  const valid = Number.isInteger(size) && size >= 16 && size <= 4096 && (strategy === "semantic" ? Number.isFinite(threshold) && threshold >= 0 && threshold <= 1 : Number.isInteger(overlap) && overlap >= 0 && overlap < size);
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  const handleUpload = async () => {
    if (!file || !valid) return;
    setUploading(true);
    setError("");
    setStatus("Uploading...");

    try {
      const result = await uploadDocument(file);
      setStatus(`Uploaded: ${result.filename}. Processing...`);

      await processDocument(result.document_id, {
        strategy,
        chunk_size: size,
        chunk_overlap: strategy === "semantic" ? 0 : overlap,
        semantic_threshold: strategy === "semantic" ? threshold : undefined,
      });
      setStatus(`Document indexed successfully! (ID: ${result.document_id})`);
    } catch (e: any) {
      setError(e.message || "Upload failed");
      setStatus("");
    } finally {
      setUploading(false);
    }
  };

  return (
    <div>
      <h1 className="text-2xl font-bold mb-6">Upload Document</h1>
      <div className="bg-white rounded-xl border border-gray-200 p-8 max-w-xl">
        <label className="block mb-2 text-sm font-medium text-gray-700">Document (PDF, DOCX, TXT, CSV — max 20 MB)</label>
        <input
          type="file"
          accept=".pdf,.docx,.txt,.csv"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
          className="block w-full text-sm text-gray-500 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-sm file:font-semibold file:bg-brand-50 file:text-brand-700 hover:file:bg-brand-100 mb-4"
        />
        <fieldset disabled={uploading} className="space-y-3 mb-5">
          <label className="block text-sm font-medium text-gray-700">
            Chunking strategy
            <select value={strategy} onChange={(e) => setStrategy(e.target.value as ChunkingStrategy)}
              className="block mt-1 w-full rounded-lg border border-gray-200 p-2">
              <option value="recursive">Recursive (default)</option>
              <option value="fixed">Fixed token windows</option>
              <option value="semantic">Semantic (embedding similarity)</option>
            </select>
          </label>
          <label className="block text-sm font-medium text-gray-700">
            Maximum chunk tokens
            <input type="number" min={16} max={4096} value={size} onChange={(e) => setSize(e.target.valueAsNumber)}
              className="block mt-1 w-full rounded-lg border border-gray-200 p-2" />
          </label>
          {strategy === "semantic" ? (
            <label className="block text-sm font-medium text-gray-700">
              Similarity threshold (0–1)
              <input type="number" min={0} max={1} step={0.05} value={threshold}
                onChange={(e) => setThreshold(e.target.valueAsNumber)}
                className="block mt-1 w-full rounded-lg border border-gray-200 p-2" />
              <span className="block mt-1 text-xs text-gray-500">No overlap; extra embedding calls are needed. Higher thresholds split more often.</span>
            </label>
          ) : (
            <label className="block text-sm font-medium text-gray-700">
              Overlap tokens
              <input type="number" min={0} max={Math.max(0, size - 1)} value={overlap}
                onChange={(e) => setOverlap(e.target.valueAsNumber)}
                className="block mt-1 w-full rounded-lg border border-gray-200 p-2" />
            </label>
          )}
          <p className="text-xs text-gray-500">Indexing an existing document replaces its previous chunks.</p>
          {!valid && <p className="text-xs text-red-600">Enter a valid chunk size, overlap or threshold.</p>}
        </fieldset>
        <button
          onClick={handleUpload}
          disabled={!file || uploading || !valid}
          className="px-6 py-2.5 bg-brand-600 text-white rounded-lg text-sm font-medium hover:bg-brand-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
        >
          {uploading ? "Processing..." : "Upload & Index"}
        </button>
        {status && <p className="mt-4 text-sm text-gray-600">{status}</p>}
        {error && <p className="mt-4 text-sm text-red-600">{error}</p>}
      </div>
    </div>
  );
}
