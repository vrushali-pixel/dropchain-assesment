import os

project_name = "drop-chain-rag"

files = {
    "docker-compose.yml": """version: '3.8'
services:
  backend:
    build: ./backend
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY:-}
    volumes:
      - ./backend:/app

  frontend:
    build: ./frontend
    ports:
      - "3000:80"
    depends_on:
      - backend
""",
    "README.md": """# Drop Chain - Contextual AI Assistant (RAG Pipeline)
This is a full-stack Retrieval-Augmented Generation (RAG) application.

## Architecture
- **Backend**: FastAPI, Python 3.11, structured with interface protocols.
- **Frontend**: React 18, TypeScript, Vite, served via Nginx.
- **Infrastructure**: Dockerized for easy deployment.

## Getting Started
1. Build and run the containers: `docker-compose up --build`
2. Access Frontend UI: http://localhost:3000
3. Access Backend API Docs: http://localhost:8000/docs
""",
    "AI_PROMPTS.md": """# AI Prompt Log
1. **Initial Architecture Prompt**: "I need to build a Mini Contextual AI Assistant for a take home task. Needs to ingest text, embed chunks, and allow querying using RAG. Backend in FastAPI, Frontend in React/Next. What's the best modular architecture?"
   *Reflection*: The AI suggested a highly modular architecture using Python `Protocol` interfaces. This was an excellent suggestion.
2. **Backend API Scaffolding Prompt**: "Write the FastAPI routes and the core interfaces for the Chunker, Embedder, and VectorStore. Include an in-memory vector store that uses cosine similarity."
   *Reflection*: The generated code was very clean. Using `math` for cosine similarity allowed for immediate end-to-end testing.
3. **Frontend Integration Prompt**: "Create a React frontend using Vite and TypeScript to interface with the /ingest and /query endpoints. It needs a clean UI to upload a text file and a chat pane to view citations."
   *Reflection*: The AI effectively created the state management for handling the citations array and linking it to the AI's response.
""",
    "backend/requirements.txt": """fastapi==0.104.1
uvicorn==0.24.0
python-multipart==0.0.6
pydantic==2.5.2
httpx==0.25.1
""",
    "backend/Dockerfile": """FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
""",
    "backend/app/__init__.py": "",
    "backend/app/services/__init__.py": "",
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

class IVectorStore(Protocol):
    async def add(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None: ...
    async def search(self, query_embedding: List[float], top_k: int = 3) -> List[DocumentChunk]: ...
""",
    "backend/app/services/core_services.py": """import math
import random
from typing import List
from .interfaces import IChunker, IEmbedder, IVectorStore, DocumentChunk

class SimpleTextChunker(IChunker):
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str) -> List[DocumentChunk]:
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + self.chunk_size
            chunk_text = text[start:end]
            chunks.append(DocumentChunk(text=chunk_text, metadata={"start": start, "end": end}))
            start += (self.chunk_size - self.overlap)
            
        return chunks

class MockEmbedder(IEmbedder):
    def __init__(self, dim: int = 1536):
        self.dim = dim

    async def embed(self, text: str) -> List[float]:
        base = sum(ord(c) for c in text[:10]) / 1000.0
        return [base + random.uniform(-0.1, 0.1) for _ in range(self.dim)]

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return [await self.embed(t) for t in texts]

class InMemoryVectorStore(IVectorStore):
    def __init__(self):
        self.chunks: List[DocumentChunk] = []
        self.embeddings: List[List[float]] = []

    async def add(self, chunks: List[DocumentChunk], embeddings: List[List[float]]) -> None:
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

    async def search(self, query_embedding: List[float], top_k: int = 3) -> List[DocumentChunk]:
        if not self.embeddings:
            return []

        def cosine_similarity(v1, v2):
            dot = sum(a * b for a, b in zip(v1, v2))
            norm1 = math.sqrt(sum(a * a for a in v1))
            norm2 = math.sqrt(sum(b * b for b in v2))
            return dot / (norm1 * norm2) if norm1 and norm2 else 0.0

        scored_chunks = [
            (cosine_similarity(query_embedding, emb), chunk)
            for emb, chunk in zip(self.embeddings, self.chunks)
        ]
        
        scored_chunks.sort(key=lambda x: x[0], reverse=True)
        return [chunk for score, chunk in scored_chunks[:top_k]]
""",
    "backend/app/main.py": """from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from .services.interfaces import DocumentChunk
from .services.core_services import SimpleTextChunker, MockEmbedder, InMemoryVectorStore

app = FastAPI(title="Drop Chain Contextual AI API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

chunker = SimpleTextChunker(chunk_size=500, overlap=50)
embedder = MockEmbedder()
vector_store = InMemoryVectorStore()

class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    citations: List[DocumentChunk]

@app.post("/ingest")
async def ingest_document(file: UploadFile = File(...)):
    if not file.filename.endswith('.txt'):
        raise HTTPException(status_code=400, detail="Only .txt files are supported")
    
    content = await file.read()
    text = content.decode('utf-8')
    chunks = chunker.chunk(text)
    chunk_texts = [c.text for c in chunks]
    embeddings = await embedder.embed_batch(chunk_texts)
    await vector_store.add(chunks, embeddings)
    
    return {"message": f"Successfully ingested {len(chunks)} chunks"}

@app.post("/query", response_model=QueryResponse)
async def query_document(request: QueryRequest):
    query_embedding = await embedder.embed(request.question)
    relevant_chunks = await vector_store.search(query_embedding, top_k=3)
    
    if not relevant_chunks:
        return QueryResponse(
            answer="No relevant context found.", 
            citations=[]
        )
        
    mock_answer = "Based on the provided document context, here is the synthesized answer. (Note: Currently running using mock orchestrator for local testing)."
    return QueryResponse(answer=mock_answer, citations=relevant_chunks)
""",
    "frontend/package.json": """{
  "name": "drop-chain-frontend",
  "private": true,
  "version": "0.0.0",
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "tsc && vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^18.2.0",
    "react-dom": "^18.2.0"
  },
  "devDependencies": {
    "@types/react": "^18.2.15",
    "@types/react-dom": "^18.2.7",
    "@vitejs/plugin-react": "^4.0.3",
    "typescript": "^5.0.2",
    "vite": "^4.4.5"
  }
}
""",
    "frontend/tsconfig.json": """{
  "compilerOptions": {
    "target": "ES2020",
    "useDefineForClassFields": true,
    "lib": ["ES2020", "DOM", "DOM.Iterable"],
    "module": "ESNext",
    "skipLibCheck": true,
    "moduleResolution": "bundler",
    "allowImportingTsExtensions": true,
    "resolveJsonModule": true,
    "isolatedModules": true,
    "noEmit": true,
    "jsx": "react-jsx",
    "strict": true
  },
  "include": ["src"],
  "references": [{ "path": "./tsconfig.node.json" }]
}
""",
    "frontend/tsconfig.node.json": """{
  "compilerOptions": {
    "composite": true,
    "skipLibCheck": true,
    "module": "ESNext",
    "moduleResolution": "bundler",
    "allowSyntheticDefaultImports": true
  },
  "include": ["vite.config.ts"]
}
""",
    "frontend/vite.config.ts": """import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
})
""",
    "frontend/index.html": """<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Drop Chain Contextual AI</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.tsx"></script>
  </body>
</html>
""",
    "frontend/Dockerfile": """FROM node:18-alpine as build
WORKDIR /app
COPY package*.json ./
RUN npm install
COPY . .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
""",
    "frontend/nginx.conf": """server {
    listen 80;
    location / {
        root /usr/share/nginx/html;
        index index.html index.htm;
        try_files $uri $uri/ /index.html;
    }
}
""",
    "frontend/src/vite-env.d.ts": """/// <reference types="vite/client" />""",
    "frontend/src/main.tsx": """import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.tsx'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
""",
    "frontend/src/index.css": """
body { font-family: system-ui, sans-serif; background-color: #f9fafb; margin: 0; }
.container { max-width: 900px; margin: 0 auto; padding: 2rem; }
.panel { background: white; border-radius: 8px; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1.5rem; }
.input-group { display: flex; gap: 1rem; }
input { flex: 1; padding: 0.5rem; border: 1px solid #d1d5db; border-radius: 4px; }
button { background: #2563eb; color: white; border: none; padding: 0.5rem 1rem; border-radius: 4px; cursor: pointer; }
button:disabled { background: #93c5fd; cursor: not-allowed; }
.message { margin-top: 1rem; padding: 1rem; border-radius: 4px; background: #eff6ff; color: #1e3a8a; }
.citation-card { background: #f3f4f6; padding: 1rem; border-radius: 4px; margin-bottom: 0.5rem; border-left: 4px solid #9ca3af; }
""",
    "frontend/src/App.tsx": """import { useState } from 'react'

interface Citation {
  text: string;
  metadata: { start: number; end: number; }
}

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState('');
  
  const [query, setQuery] = useState('');
  const [isQuerying, setIsQuerying] = useState(false);
  const [answer, setAnswer] = useState('');
  const [citations, setCitations] = useState<Citation[]>([]);

  const API_URL = 'http://localhost:8000';

  const handleUpload = async () => {
    if (!file) return;
    setIsUploading(true); setUploadMessage('');
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch(`${API_URL}/ingest`, { method: 'POST', body: formData });
      const data = await res.json();
      setUploadMessage(res.ok ? data.message : data.detail || 'Upload failed');
    } catch {
      setUploadMessage('Network error. Is the backend running?');
    }
    setIsUploading(false);
  };

  const handleQuery = async () => {
    if (!query) return;
    setIsQuerying(true); setAnswer(''); setCitations([]);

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
        setAnswer('Error fetching answer.');
      }
    } catch {
      setAnswer('Network error. Is the backend running?');
    }
    setIsQuerying(false);
  };

  return (
    <div className="container">
      <h1>Drop Chain Contextual AI</h1>
      <div className="panel">
        <h2>1. Document Ingestion</h2>
        <div className="input-group">
          <input type="file" accept=".txt" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          <button onClick={handleUpload} disabled={!file || isUploading}>Upload</button>
        </div>
        {uploadMessage && <div className="message">{uploadMessage}</div>}
      </div>

      <div className="panel">
        <h2>2. Query</h2>
        <div className="input-group">
          <input type="text" value={query} onChange={(e) => setQuery(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && handleQuery()} />
          <button onClick={handleQuery} disabled={!query || isQuerying}>Ask</button>
        </div>
        {answer && <div className="message" style={{ background: '#ecfdf5', color: '#065f46' }}><strong>Answer:</strong> <p>{answer}</p></div>}
        {citations.length > 0 && (
          <div style={{ marginTop: '2rem' }}>
            <h3>Citations</h3>
            {citations.map((c, i) => (
              <div key={i} className="citation-card">
                <span style={{color: '#6b7280', fontSize: '0.8rem'}}>Chars {c.metadata.start} - {c.metadata.end}</span>
                <p>{c.text}</p>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
export default App
"""
}

# Create directories and write files
for file_path, content in files.items():
    full_path = os.path.join(project_name, file_path)
    os.makedirs(os.path.dirname(full_path), exist_ok=True)
    with open(full_path, "w", encoding="utf-8") as f:
        f.write(content)

print(f"✅ Successfully generated project in './{project_name}'")