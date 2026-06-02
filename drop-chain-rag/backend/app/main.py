import os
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
