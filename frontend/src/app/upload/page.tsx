"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { uploadDocument, processDocument } from "@/lib/api";

export default function UploadPage() {
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  const handleUpload = async () => {
    if (!file) return;
    setUploading(true);
    setError("");
    setStatus("Uploading...");

    try {
      const result = await uploadDocument(file);
      setStatus(`Uploaded: ${result.filename}. Processing...`);

      await processDocument(result.document_id);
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
        <button
          onClick={handleUpload}
          disabled={!file || uploading}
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
