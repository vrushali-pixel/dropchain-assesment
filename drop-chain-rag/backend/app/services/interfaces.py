from typing import Protocol, List, Dict, Any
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
