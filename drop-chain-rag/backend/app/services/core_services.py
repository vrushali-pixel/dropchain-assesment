import math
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
        context_str = "\n\n".join([f"[Context Chunk]:\n{c.text}" for c in context_chunks])
        
        system_prompt = (
            "You are a strict Contextual AI Assistant. Your task is to answer the user's question relying ONLY "
            "on the provided context data below. If the answer cannot be confidently derived from the context, "
            "state clearly that you cannot find the answer within the uploaded document. Do not use outside knowledge."
        )
        
        user_prompt = f"Context:\n{context_str}\n\nQuestion: {query}"
        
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
            f"[MOCK MODE - NO API KEY DETECTED]\n"
            f"Successfully simulated context analysis engine. Found {len(context_chunks)} relevant references. "
            f"Top Source Snippet: \"{context_chunks[0].text[:120]}...\""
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
