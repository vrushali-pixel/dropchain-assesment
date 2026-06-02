# AI Prompt Log
1. **Initial Architecture Prompt**: "I need to build a Mini Contextual AI Assistant for a take home task. Needs to ingest text, embed chunks, and allow querying using RAG. Backend in FastAPI, Frontend in React/Next. What's the best modular architecture?"
   *Reflection*: The AI suggested a highly modular architecture using Python `Protocol` interfaces. This was an excellent suggestion.
2. **Backend API Scaffolding Prompt**: "Write the FastAPI routes and the core interfaces for the Chunker, Embedder, and VectorStore. Include an in-memory vector store that uses cosine similarity."
   *Reflection*: The generated code was very clean. Using `math` for cosine similarity allowed for immediate end-to-end testing.
3. **Frontend Integration Prompt**: "Create a React frontend using Vite and TypeScript to interface with the /ingest and /query endpoints. It needs a clean UI to upload a text file and a chat pane to view citations."
   *Reflection*: The AI effectively created the state management for handling the citations array and linking it to the AI's response.
