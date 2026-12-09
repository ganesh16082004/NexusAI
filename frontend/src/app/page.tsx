import Link from "next/link";

export default function Home() {
  return (
    <div className="max-w-3xl mx-auto text-center pt-8">
      <h1 className="text-4xl font-bold text-gray-900 mb-4">
        Production RAG Knowledge Assistant
      </h1>
      <p className="text-lg text-gray-600 mb-10">
        Upload documents, ask questions, and get citation-grounded answers with full retrieval transparency.
      </p>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <Link href="/upload" className="bg-white rounded-xl border border-gray-200 p-6 hover:border-brand-300 hover:shadow-sm transition-all">
          <h2 className="font-semibold text-gray-900 mb-2">Upload</h2>
          <p className="text-sm text-gray-500">Upload PDF documents for indexing</p>
        </Link>
        <Link href="/chat" className="bg-white rounded-xl border border-gray-200 p-6 hover:border-brand-300 hover:shadow-sm transition-all">
          <h2 className="font-semibold text-gray-900 mb-2">Chat</h2>
          <p className="text-sm text-gray-500">Ask questions with cited answers</p>
        </Link>
        <Link href="/evals" className="bg-white rounded-xl border border-gray-200 p-6 hover:border-brand-300 hover:shadow-sm transition-all">
          <h2 className="font-semibold text-gray-900 mb-2">Evals</h2>
          <p className="text-sm text-gray-500">Run retrieval evaluation suite</p>
        </Link>
      </div>
      <div className="mt-12 p-6 bg-white rounded-xl border border-gray-200 shadow-sm text-left">
        <h3 className="font-semibold text-gray-900 mb-3">Tech Stack</h3>
        <p className="text-sm text-gray-600 leading-relaxed">
          FastAPI · LangChain · PostgreSQL + pgvector · OpenAI · Next.js · TypeScript · Tailwind CSS · Docker
        </p>
      </div>
    </div>
  );
}
