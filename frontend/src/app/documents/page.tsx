"use client";

import { useEffect, useState } from "react";
import { listDocuments, Document } from "@/lib/api";

export default function DocumentsPage() {
  const [docs, setDocs] = useState<Document[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    listDocuments()
      .then((data) => setDocs(data.documents))
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  const statusColor = (s: string) => {
    switch (s) {
      case "indexed": return "text-green-700 bg-green-50";
      case "uploaded": return "text-yellow-700 bg-yellow-50";
      case "processing": return "text-blue-700 bg-blue-50";
      case "failed": return "text-red-700 bg-red-50";
      default: return "text-gray-600 bg-gray-50";
    }
  };

  return (
    <div>
      <h1 className="text-2xl font-bold mb-6">Documents</h1>
      {loading ? (
        <p className="text-gray-500">Loading...</p>
      ) : docs.length === 0 ? (
        <p className="text-gray-500">No documents uploaded yet.</p>
      ) : (
        <div className="space-y-3">
          {docs.map((doc) => (
            <div key={doc.id} className="bg-white rounded-xl border border-gray-200 p-5 flex items-center justify-between">
              <div>
                <p className="font-medium text-gray-900">{doc.filename}</p>
                <p className="text-sm text-gray-500 mt-0.5">
                  {doc.page_count ? `${doc.page_count} ${doc.filename.toLowerCase().endsWith(".pdf") ? "pages" : "source sections"}` : ""} · {new Date(doc.created_at).toLocaleDateString()}
                </p>
                {doc.error_message && (
                  <p className="text-xs text-red-500 mt-1">{doc.error_message}</p>
                )}
              </div>
              <span className={`text-xs font-medium px-2.5 py-1 rounded-full ${statusColor(doc.status)}`}>
                {doc.status}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
