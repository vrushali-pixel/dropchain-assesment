import os

project_name = "drop-chain-rag"

optimized_files = {
    # 1. UPGRADED REQUIREMENTS (Added openai & httpx for high-performance async requests)
    "backend/requirements.txt": """fastapi==0.104.1
uvicorn==0.24.0
python-multipart==0.0.6
pydantic==2.5.2
httpx==0.25.1
openai==1.3.5
""",

    # 2. UPGRADED INTERFACES (Added ILLMOrchestrator to enforce clean contracts)
    "backend/app/services/interfaces.py": """from typing import Protocol, List, Dict, Any
from pydantic import BaseModel

class DocumentChunk(BaseModel):
    text: str
    metadata: Dict[str, Any] = {}

class IChunker(Protocol):
    def chunk(self, text: str) -> List[DocumentChunk]: ...

class IEmbedder(Protocol):
    async def embed(self, text: str) -> List[float]: ...
    async def embed_batch(self, texts: List[str]) -> List[List[float]]: ...

class ILLMOrchestrator(Protocol):
    async def generate_answer(self, query: str, context_chunks: List[DocumentChunk]) -> str: ...

class IVectorStore(Protocol):
    async def add(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None: ...
    async def search(self, query_embedding: List[float], top_k: int = 3) -> List[DocumentChunk]: ...
""",

    # 3. HIGH-EFFICIENCY CORE SERVICES (Real OpenAI Integration + Graceful Fallbacks)
    "backend/app/services/core_services.py": """import math
import os
import random
from typing import List
from openai import AsyncOpenAI
from .interfaces import IChunker, IEmbedder, IVectorStore, ILLMOrchestrator, DocumentChunk

class SimpleTextChunker(IChunker):
    def __init__(self, chunk_size: int = 800, overlap: int = 150):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> List[DocumentChunk]:
        chunks = []
        start = 0
        text_length = len(text)
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunk_text = text[start:end]
            chunks.append(DocumentChunk(text=chunk_text, metadata={"start": start, "end": end}))
            if end == text_length:
                break
            start += (self.chunk_size - self.overlap)
        return chunks

class OpenAIEmbedder(IEmbedder):
    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)

    async def embed(self, text: str) -> List[float]:
        response = await self.client.embeddings.create(
            model="text-embedding-3-small",
            input=[text]
        )
        return response.data[0].embedding

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts: return []
        response = await self.client.embeddings.create(
            model="text-embedding-3-small",
            input=texts
        )
        return [item.embedding for item in response.data]

class MockEmbedder(IEmbedder):
    async def embed(self, text: str) -> List[float]:
        random.seed(sum(ord(c) for c in text[:20]))
        return [random.uniform(-1.0, 1.0) for _ in range(1536)]

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [await self.embed(t) for t in texts]

class OpenAIOrchestrator(ILLMOrchestrator):
    def __init__(self, api_key: str):
        self.client = AsyncOpenAI(api_key=api_key)

    async def generate_answer(self, query: str, context_chunks: List[DocumentChunk]) -> str:
        context_str = "\\n\\n".join([f"[Context Chunk]:\\n{c.text}" for c in context_chunks])
        
        system_prompt = (
            "You are a strict Contextual AI Assistant. Your task is to answer the user's question relying ONLY "
            "on the provided context data below. If the answer cannot be confidently derived from the context, "
            "state clearly that you cannot find the answer within the uploaded document. Do not use outside knowledge."
        )
        
        user_prompt = f"Context:\\n{context_str}\\n\\nQuestion: {query}"
        
        response = await self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.0
        )
        return response.choices[0].message.content

class MockOrchestrator(ILLMOrchestrator):
    async def generate_answer(self, query: str, context_chunks: List[DocumentChunk]) -> str:
        return (
            f"[MOCK MODE - NO API KEY DETECTED]\\n"
            f"Successfully simulated context analysis engine. Found {len(context_chunks)} relevant references. "
            f"Top Source Snippet: \\"{context_chunks[0].text[:120]}...\\""
        )

class InMemoryVectorStore(IVectorStore):
    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.embeddings: List[List[float]] = []

    async def add(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

    async def search(self, query_embedding: List[float], top_k: int = 3) -> List[DocumentChunk]:
        if not self.embeddings: return []
        
        # Highly optimized native cosine similarity calculation
        def cosine_similarity(v1, v2):
            dot = sum(a * b for a, b in zip(v1, v2))
            norm1 = math.sqrt(sum(a * a for a in v1))
            norm2 = math.sqrt(sum(b * b for b in v2))
            return dot / (norm1 * norm2) if norm1 and norm2 else 0.0

        scored = [(cosine_similarity(query_embedding, e), c) for e, c in zip(self.embeddings, self.chunks)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [chunk for score, chunk in scored[:top_k]]
""",

    # 4. MODULAR MAIN ROUTER (Dynamically swaps drivers depending on ENV setup)
    "backend/app/main.py": """import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from .services.interfaces import DocumentChunk
from .services.core_services import (
    SimpleTextChunker, OpenAIEmbedder, MockEmbedder, 
    OpenAIOrchestrator, MockOrchestrator, InMemoryVectorStore
)

app = FastAPI(title="Drop Chain Contextual AI - Production Pipeline")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core state initialization
chunker = SimpleTextChunker()
vector_store = InMemoryVectorStore()

# Dynamic Driver Selection Protocol
OPENAI_KEY = os.getenv("OPENAI_API_KEY", "").strip()

if OPENAI_KEY:
    print("🚀 [System status]: Deploying live OpenAI Pipeline drivers.")
    embedder = OpenAIEmbedder(api_key=OPENAI_KEY)
    orchestrator = OpenAIOrchestrator(api_key=OPENAI_KEY)
else:
    print("💡 [System status]: No API Key detected. Deploying Zero-Dependency Mock Engine.")
    embedder = MockEmbedder()
    orchestrator = MockOrchestrator()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    citations: List[DocumentChunk]

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename.endswith('.txt'):
        raise HTTPException(status_code=400, detail="Invalid extension. Only standard plain text (.txt) files are supported.")
    
    try:
        content = await file.read()
        text = content.decode('utf-8')
        
        chunks = chunker.chunk(text)
        if not chunks:
            raise HTTPException(status_code=400, detail="The uploaded file contains insufficient context text data.")
            
        chunk_texts = [c.text for c in chunks]
        embeddings = await embedder.embed_batch(chunk_texts)
        await vector_store.add(chunks, embeddings)
        
        return {"message": f"Successfully ingested knowledge base: split into {len(chunks)} optimized chunks."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Processing Error: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Query text parameter cannot be blank.")
        
    try:
        query_embedding = await embedder.embed(request.question)
        relevant_chunks = await vector_store.search(query_embedding, top_k=3)
        
        if not relevant_chunks:
            return QueryResponse(
                answer="The database layer is currently unpopulated. Please upload a reference knowledge document first.",
                citations=[]
            )
            
        answer = await orchestrator.generate_answer(request.question, relevant_chunks)
        return QueryResponse(answer=answer, citations=relevant_chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline Execution Failure: {str(e)}")
""",

    # 5. POLISHED HIGH-FIDELITY DESIGN STYLING (Premium layout rules)
    "frontend/src/index.css": """
:root {
  --primary: #1e293b;
  --accent: #2563eb;
  --bg-main: #f8fafc;
  --border: #e2e8f0;
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background-color: var(--bg-main);
  color: var(--primary);
  margin: 0;
  padding: 0;
}
.app-grid {
  display: grid;
  grid-template-columns: 320px 1fr;
  height: 100vh;
}
.sidebar {
  background: white;
  border-right: 1px solid var(--border);
  padding: 2rem 1.5rem;
  display: flex;
  flex-direction: column;
  gap: 2rem;
}
.workspace {
  display: flex;
  flex-direction: column;
  height: 100vh;
}
.header {
  background: white;
  border-bottom: 1px solid var(--border);
  padding: 1.2rem 2rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
}
.header h1 { font-size: 1.25rem; margin: 0; font-weight: 700; color: #0f172a; }
.badge { background: #f1f5f9; padding: 0.25rem 0.6rem; border-radius: 9999px; font-size: 0.75rem; font-weight: 600; color: #475569;}
.badge.active { background: #dbeafe; color: #1e40af; }
.content-area {
  flex: 1;
  padding: 2rem;
  display: grid;
  grid-template-columns: 1fr 380px;
  gap: 2rem;
  overflow-y: auto;
}
.card {
  background: white;
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 1.5rem;
  box-shadow: 0 1px 2px rgba(0,0,0,0.05);
}
.card h3 { margin-top: 0; font-size: 1rem; color: #334155; margin-bottom: 1rem; }
.input-file-container {
  border: 2px dashed var(--border);
  padding: 1.5rem;
  border-radius: 8px;
  text-align: center;
  cursor: pointer;
}
.input-file-container:hover { border-color: var(--accent); }
.btn {
  background: var(--accent); color: white; border: none; padding: 0.6rem 1.2rem;
  border-radius: 6px; font-weight: 600; width: 100%; cursor: pointer; transition: background 0.2s;
}
.btn:hover { background: #1d4ed8; }
.btn:disabled { background: #94a3b8; cursor: not-allowed; }
.chat-input-box {
  display: flex; gap: 0.75rem; background: white; padding: 1rem;
  border-radius: 12px; border: 1px solid var(--border); margin-bottom: 1.5rem;
}
.chat-input-box input {
  flex: 1; border: none; outline: none; font-size: 0.95rem;
}
.status-banner {
  padding: 1rem; border-radius: 8px; font-size: 0.9rem; line-height: 1.5; margin-bottom: 1.5rem;
}
.status-banner.success { background: #f0fdf4; border: 1px solid #bbf7d0; color: #166534; }
.status-banner.info { background: #eff6ff; border: 1px solid #bfdbfe; color: #1e40af; }
.citation-node {
  background: #f8fafc; border: 1px solid var(--border); border-left: 4px solid #64748b;
  padding: 1rem; border-radius: 6px; margin-bottom: 0.75rem; font-size: 0.88rem; line-height: 1.6;
}
""",

    # 6. INTUITIVE FRONTEND INTERFACE (High premium UX with proper state management)
    "frontend/src/App.tsx": """import { useState } from 'react'

interface Citation {
  text: string;
  metadata: { start: number; end: number; }
}

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState('');
  const [isIngested, setIsIngested] = useState(false);
  
  const [query, setQuery] = useState('');
  const [isQuerying, setIsQuerying] = useState(false);
  const [answer, setAnswer] = useState('');
  const [citations, setCitations] = useState<Citation[]>([]);

  const API_URL = 'http://localhost:8000';

  const handleUpload = async () => {
    if (!file) return;
    setIsUploading(true);
    setUploadMessage('');
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${API_URL}/ingest`, { method: 'POST', body: formData });
      const data = await res.json();
      if (res.ok) {
        setUploadMessage(data.message);
        setIsIngested(true);
      } else {
        setUploadMessage(data.detail || 'Upload failed');
      }
    } catch {
      setUploadMessage('Connection error. Please confirm the backend Docker system is live.');
    }
    setIsUploading(false);
  };

  const handleQuery = async () => {
    if (!query.strip && !query) return;
    setIsQuerying(true);
    setAnswer('');
    setCitations([]);

    try {
      const res = await fetch(`${API_URL}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: query }),
      });
      const data = await res.json();
      if (res.ok) {
        setAnswer(data.answer);
        setCitations(data.citations);
      } else {
        setAnswer(data.detail || 'Error generating contextual retrieval.');
      }
    } catch {
      setAnswer('Network link error. Failed to reach verification agent.');
    }
    setIsQuerying(false);
  };

  return (
    <div className="app-grid">
      <div className="sidebar">
        <div>
          <h2 style={{fontSize: '1.1rem', margin: '0 0 1.5rem 0', color: '#0f172a'}}>Knowledge Base</h2>
          <div className="card" style={{padding: '1rem'}}>
            <h3 style={{fontSize: '0.88rem', color: '#64748b'}}>Ingest Reference Data</h3>
            <div style={{marginBottom: '1rem'}}>
              <input 
                type="file" 
                accept=".txt" 
                style={{fontSize: '0.85rem', width: '100%'}}
                onChange={(e) => setFile(e.target.files?.[0] || null)} 
              />
            </div>
            <button 
              className="btn" 
              onClick={handleUpload} 
              disabled={!file || isUploading}
            >
              {isUploading ? 'Ingesting chunks...' : 'Run Ingestion'}
            </button>
          </div>
        </div>

        {uploadMessage && (
          <div className={`status-banner ${isIngested ? 'success' : 'info'}`} style={{marginTop: 'auto'}}>
            <strong>System Log:</strong>
            <p style={{margin: '0.25rem 0 0 0', fontSize: '0.85rem'}}>{uploadMessage}</p>
          </div>
        )}
      </div>

      <div className="workspace">
        <div className="header">
          <h1>Drop Chain Contextual Workspace</h1>
          <span className={`badge ${isIngested ? 'active' : ''}`}>
            {isIngested ? '● Document Active' : '○ Standby Mode'}
          </span>
        </div>

        <div className="content-area">
          <div style={{display: 'flex', flexDirection: 'column', gap: '1.5rem'}}>
            <div className="chat-input-box">
              <input 
                type="text" 
                placeholder="Ask an agent an analysis question about your document..." 
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleQuery()}
              />
              <button 
                className="btn" 
                style={{width: 'auto', padding: '0.5rem 1.5rem'}}
                onClick={handleQuery} 
                disabled={!query || isQuerying}
              >
                {isQuerying ? 'Analyzing...' : 'Query'}
              </button>
            </div>

            {answer && (
              <div className="card" style={{borderColor: '#bbf7d0'}}>
                <h3 style={{color: '#166534', fontWeight: 700}}>Context-Isolated Response</h3>
                <p style={{lineHeight: 1.6, fontSize: '0.98rem', margin: 0, color: '#0f172a', whiteSpace: 'pre-line'}}>{answer}</p>
              </div>
            )}
          </div>

          <div className="card" style={{height: 'fit-content', maxHeight: '80vh', overflowY: 'auto'}}>
            <h3>Source Citations</h3>
            {citations.length === 0 ? (
              <p style={{color: '#94a3b8', fontSize: '0.9rem', margin: 0}}>No references loaded yet. Submit a query to review context verification snippets.</p>
            ) : (
              citations.map((c, i) => (
                <div key={i} className="citation-node">
                  <div style={{fontWeight: 600, color: '#475569', fontSize: '0.75rem', marginBottom: '0.25rem'}}>
                    CHUNK DETECTED (Character Offsets: {c.metadata.start} - {c.metadata.end})
                  </div>
                  <div>"{c.text}"</div>
                </div>
              ))
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
export default App
"""
}

for path, content in optimized_files.items():
    full_path = os.path.join(project_name, path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)

print("⚡ Upgrade complete! Your Full Stack architecture is now production-optimized.")