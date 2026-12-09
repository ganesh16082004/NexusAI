"use client";

import { useState } from "react";
import { sendChatQuery, ChatResponse, Citation, RetrievedChunk } from "@/lib/api";

export default function ChatPage() {
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<ChatResponse | null>(null);
  const [error, setError] = useState("");
  const [showDebug, setShowDebug] = useState(false);
  const [selectedChunk, setSelectedChunk] = useState<RetrievedChunk | null>(null);

  const handleAsk = async () => {
    if (!question.trim()) return;
    setLoading(true);
    setError("");
    setResponse(null);
    setSelectedChunk(null);

    try {
      const result = await sendChatQuery(question.trim());
      setResponse(result);
    } catch (e: any) {
      setError(e.message || "Query failed");
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleAsk();
    }
  };

  const renderAnswerWithCitations = (answer: string, citations: Citation[]) => {
    const parts = answer.split(/(\[(\d+)\])/g);
    return parts.map((part, i) => {
      const citeIdx = parseInt(part);
      if (!isNaN(citeIdx) && citations.length > 0 && /^\[\d+\]$/.test(parts[i - 1] || "")) {
        return null;
      }
      if (/^\[\d+\]$/.test(part)) {
        const num = parseInt(part.replace(/[\[\]]/g, ""));
        const citation = citations[num - 1];
        return citation ? (
          <span key={i} className="inline-flex items-center">
            <span className="text-brand-600 font-medium text-xs bg-brand-50 px-1 rounded cursor-pointer" title={`${citation.document_name}, ${citation.document_name.toLowerCase().endsWith(".pdf") ? "Page" : "Section"} ${citation.page_number || "N/A"}`}>
              [{num}]
            </span>
          </span>
        ) : (
          <span key={i} className="text-gray-400">{part}</span>
        );
      }
      return <span key={i}>{part}</span>;
    });
  };

  return (
    <div>
      <h1 className="text-2xl font-bold mb-6">Chat</h1>

      <div className="mb-6">
        <div className="flex gap-3">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a question about your documents..."
            className="flex-1 px-4 py-3 bg-white border border-gray-200 rounded-xl text-sm focus:outline-none focus:ring-2 focus:ring-brand-500 focus:border-transparent"
            disabled={loading}
          />
          <button
            onClick={handleAsk}
            disabled={loading || !question.trim()}
            className="px-6 py-3 bg-brand-600 text-white rounded-xl text-sm font-medium hover:bg-brand-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            {loading ? "..." : "Ask"}
          </button>
        </div>
        {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
      </div>

      {loading && (
        <div className="bg-white rounded-xl border border-gray-200 p-8 text-center">
          <p className="text-gray-500">Searching documents and generating answer...</p>
        </div>
      )}

      {response && (
        <div className="space-y-6">
          {/* Answer */}
          <div className="bg-white rounded-xl border border-gray-200 p-6">
            <h2 className="text-sm font-semibold text-gray-500 uppercase tracking-wide mb-3">Answer</h2>
            <div className="text-gray-800 leading-relaxed whitespace-pre-wrap">
              {renderAnswerWithCitations(response.answer, response.citations)}
            </div>
          </div>

          {/* Citations */}
          {response.citations.length > 0 && (
            <div className="bg-white rounded-xl border border-gray-200 p-6">
              <h2 className="text-sm font-semibold text-gray-500 uppercase tracking-wide mb-3">
                Sources ({response.citations.length})
              </h2>
              <div className="space-y-2">
                {response.citations.map((cite, i) => (
                  <div key={i} className="text-sm p-3 bg-gray-50 rounded-lg">
                    <p className="font-medium text-gray-700">[{i + 1}] {cite.document_name} · {cite.document_name.toLowerCase().endsWith(".pdf") ? "Page" : "Section"} {cite.page_number || "N/A"}</p>
                    <p className="text-gray-600 mt-1 italic">{cite.quote}</p>
                    <p className="text-xs text-gray-400 mt-1">Relevance: {cite.relevance_score.toFixed(3)}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Metadata bar */}
          <div className="flex items-center gap-4 text-sm text-gray-500">
            <span>{response.latency_ms.toFixed(0)}ms</span>
            <span>{response.estimated_cost_usd === null ? "Cost unavailable" : `~${response.estimated_cost_usd.toFixed(5)}`}</span>
            <span>{response.token_usage.total || 0} tokens</span>
            <button
              onClick={() => setShowDebug(!showDebug)}
              className="text-brand-600 hover:text-brand-700 font-medium"
            >
              {showDebug ? "Hide Debug" : "Show Debug"}
            </button>
          </div>

          {/* Debug drawer */}
          {showDebug && (
            <div className="bg-white rounded-xl border border-gray-200 p-6">
              <h2 className="text-sm font-semibold text-gray-500 uppercase tracking-wide mb-4">Retrieval Debug</h2>
              <div className="flex gap-4 mb-4 text-xs text-gray-500">
                <span>Prompt: {response.token_usage.prompt || 0}</span>
                <span>Completion: {response.token_usage.completion || 0}</span>
                <span>Total: {response.token_usage.total || 0}</span>
              </div>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div>
                  <h3 className="text-xs font-semibold text-gray-500 mb-2">Retrieved Chunks</h3>
                  <div className="space-y-2 max-h-96 overflow-y-auto">
                    {response.retrieved_chunks.map((chunk, i) => (
                      <button
                        key={i}
                        onClick={() => setSelectedChunk(chunk)}
                        className={`w-full text-left p-3 rounded-lg border text-sm transition-colors ${
                          selectedChunk?.chunk_id === chunk.chunk_id
                            ? "border-brand-400 bg-brand-50"
                            : "border-gray-200 hover:border-gray-300"
                        }`}
                      >
                        <p className="font-medium text-gray-700 truncate">{chunk.document_name}</p>
                        <p className="text-gray-500 text-xs mt-0.5">
                          {chunk.document_name.toLowerCase().endsWith(".pdf") ? "Page" : "Section"} {chunk.page_number || "N/A"} · Vector: {chunk.vector_score.toFixed(3)} · KW: {chunk.keyword_score.toFixed(3)} · Combined: {chunk.combined_score.toFixed(3)}
                        </p>
                      </button>
                    ))}
                  </div>
                </div>
                <div>
                  <h3 className="text-xs font-semibold text-gray-500 mb-2">Chunk Preview</h3>
                  {selectedChunk ? (
                    <div className="p-4 bg-gray-50 rounded-lg text-sm text-gray-700 max-h-96 overflow-y-auto whitespace-pre-wrap">
                      {selectedChunk.content}
                    </div>
                  ) : (
                    <p className="text-sm text-gray-400">Select a chunk to preview</p>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {!response && !loading && (
        <div className="bg-white rounded-xl border border-gray-200 p-8 text-center">
          <p className="text-gray-400">Ask a question to get started</p>
        </div>
      )}
    </div>
  );
}
