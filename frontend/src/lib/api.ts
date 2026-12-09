const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export interface Document {
  id: string;
  filename: string;
  content_type: string;
  status: string;
  page_count: number | null;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface DocumentChunk {
  id: string;
  document_id: string;
  chunk_index: number;
  page_number: number | null;
  content: string;
  token_count: number | null;
}

export interface Citation {
  document_id: string;
  document_name: string;
  chunk_id: string;
  page_number: number | null;
  quote: string;
  relevance_score: number;
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  content: string;
  vector_score: number;
  keyword_score: number;
  combined_score: number;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  retrieved_chunks: RetrievedChunk[];
  latency_ms: number;
  token_usage: Record<string, number>;
  estimated_cost_usd: number | null;
}

export interface EvalMetrics {
  num_examples: number;
  retrieval_hit_rate: number;
  average_relevance_score: number;
  average_combined_score: number;
  citation_coverage: number;
  faithfulness_score: number;
  average_latency_ms: number;
}

export interface EvalResponse {
  status: string;
  metrics: EvalMetrics;
}

async function fetchApi<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const error = await res.text();
    throw new Error(error || `HTTP ${res.status}`);
  }
  return res.json();
}

export async function uploadDocument(file: File): Promise<{ document_id: string; filename: string; status: string }> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/documents/upload`, { method: "POST", body: formData });
  if (!res.ok) {
    const error = await res.text();
    throw new Error(error || "Upload failed");
  }
  return res.json();
}

export async function listDocuments(): Promise<{ documents: Document[]; total: number }> {
  return fetchApi("/documents/");
}

export async function getDocument(id: string): Promise<Document> {
  return fetchApi(`/documents/${id}`);
}

export async function getDocumentChunks(id: string): Promise<DocumentChunk[]> {
  return fetchApi(`/documents/${id}/chunks`);
}

export type ChunkingStrategy = "fixed" | "recursive" | "semantic";

export interface ChunkingOptions {
  strategy: ChunkingStrategy;
  chunk_size: number;
  chunk_overlap: number;
  semantic_threshold?: number;
}

export async function processDocument(id: string, options?: ChunkingOptions): Promise<Document> {
  const params = new URLSearchParams();
  if (options) {
    params.set("strategy", options.strategy);
    params.set("chunk_size", String(options.chunk_size));
    params.set("chunk_overlap", String(options.chunk_overlap));
    if (options.semantic_threshold !== undefined) {
      params.set("semantic_threshold", String(options.semantic_threshold));
    }
  }
  const query = params.toString();
  return fetchApi(`/documents/${id}/process${query ? "?" + query : ""}`, { method: "POST" });
}

export async function sendChatQuery(question: string, documentIds?: string[], topK?: number): Promise<ChatResponse> {
  return fetchApi("/chat/query", {
    method: "POST",
    body: JSON.stringify({ question, document_ids: documentIds, top_k: topK || 5 }),
  });
}

export async function runEvals(): Promise<EvalResponse> {
  return fetchApi("/evals/run", { method: "POST" });
}
