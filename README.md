# Local RAG API with FastAPI and llama.cpp

A Retrieval-Augmented Generation (RAG) application built with **FastAPI**, **Sentence Transformers**, and **llama.cpp**. It retrieves relevant passages from local text documents and uses a locally hosted language model to generate context-aware answers.

The project explores the core components of a RAG system, from document ingestion and semantic retrieval to prompt construction and local LLM inference, while applying a modular backend architecture.

## Overview

The application follows a straightforward RAG workflow:

1. Load text documents from a local directory.
2. Split documents into overlapping chunks.
3. Generate semantic embeddings for each chunk.
4. Store the embeddings in an in-memory vector store.
5. Retrieve relevant chunks for an incoming question.
6. Filter retrieved results using a similarity threshold.
7. Build a prompt containing the retrieved context and user query.
8. Send the prompt to a local llama.cpp server and return the generated answer.

The current application exposes a RAG endpoint through FastAPI.

## RAG Pipeline

### 1. Document Loading

Loads `.txt` files from the configured data directory and converts their contents into `Document` objects.

### 2. Document Chunking

Splits documents into smaller chunks of approximately 500 characters using sentence-based splitting and overlap.

The overlap helps preserve contextual continuity between adjacent chunks and reduces the chance of losing relevant information at chunk boundaries.

### 3. Embedding Generation

Uses the pre-trained `all-MiniLM-L6-v2` model from Sentence Transformers to convert document chunks into dense vector representations.

An earlier implementation used a simple hash-based embedder for learning purposes before being replaced by the pre-trained embedding model.

### 4. Vector Storage

Stores normalized embeddings alongside their document references in an in-memory vector store.

No external vector database is required.

### 5. Semantic Retrieval

Converts the user's query into an embedding and compares it against the stored document vectors using cosine similarity.

The retriever selects the most relevant chunks according to their similarity scores and the configured retrieval parameters.

### 6. Similarity Filtering

Applies a similarity threshold to retrieved results.

If no relevant chunk meets the threshold, the system avoids passing unrelated context to the language model and returns an "I don't know" response.

### 7. Prompt Construction

Combines the user's question with the retrieved document context to construct the prompt sent to the language model.

Prompt construction is handled on the backend.

### 8. Local LLM Inference

Sends the constructed prompt to a locally hosted llama.cpp server through its `/completion` endpoint.

The generated response and retrieved source information are then returned through the FastAPI endpoint.

## Features

- **Local RAG:** Answers questions using user-provided text documents.
- **Semantic Search:** Uses Sentence Transformers embeddings and cosine similarity for document retrieval.
- **Similarity Filtering:** Avoids generating answers when relevant context cannot be retrieved.
- **Source Attribution:** Returns metadata for the document chunks used during retrieval.
- **Local LLM Inference:** Uses llama.cpp instead of relying on a hosted LLM API.
- **Modular Architecture:** Separates document processing, retrieval, prompt construction, and LLM communication into dedicated components.

> **Note:** Chat and single-prompt generation route modules are also present in the repository, but they are not currently mounted in the FastAPI application.

## Architecture

The project separates the RAG workflow into independent components:

- **Document processing:** Loading and chunking source files.
- **Embedding:** Converting text into vector representations.
- **Vector storage:** Keeping document embeddings in memory.
- **Retrieval:** Finding relevant chunks using similarity scores.
- **Prompt construction:** Preparing the context and question for generation.
- **LLM integration:** Communicating with the local llama.cpp server.
- **API layer:** Exposing the RAG pipeline through FastAPI.

This separation keeps the individual stages understandable and makes it possible to investigate or replace components independently.

## Project Structure

```text
llama.cpp/
├── main.py
├── core/
│   └── config.py
├── models/
│   └── schemas.py
├── services/
│   └── llama_service.py
├── routes/
│   ├── chat.py
│   ├── generate.py
│   └── rag.py
├── rag_core/
│   ├── document.py
│   ├── loader.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── simple_embedder.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── prompt.py
│   ├── pipeline.py
│   └── llm.py
├── data/
├── rag_setup.py
├── requirements.txt
└── llama_cpp_setup_guide.md
```

## Installation and Setup

### Prerequisites

- Python 3.11 or later
- A local build of [llama.cpp](https://github.com/ggml-org/llama.cpp)
- A compatible GGUF language model

### 1. Clone the repository

```bash
git clone https://github.com/Alhamza-Mohamed/rag-fastapi-llamacpp.git
cd rag-fastapi-llamacpp
```

### 2. Create and activate a virtual environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
pip install sentence-transformers
```

`sentence-transformers` is installed separately because it is currently not listed in `requirements.txt`.

### 4. Start the llama.cpp server

Build llama.cpp and download a compatible GGUF model first. For example:

```powershell
.\llama-server.exe -m smollm2-1.7b-instruct-q4_k_m.gguf --n-gpu-layers 99 --port 8081
```

The example uses a local model file and GPU offloading. Adjust the model path and server options according to your hardware and model.

The default completion endpoint is:

```text
http://127.0.0.1:8081/completion
```

Make sure the configured server URL in `core/config.py` matches the address of your running llama.cpp server.

For more details, see `llama_cpp_setup_guide.md`.

### 5. Start the FastAPI application

```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

The API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

## Usage

### RAG Endpoint

Send a POST request to `/rag` with a question.

**Example question:**

```text
Tell me about machine learning.
```

**Example successful response:**

```json
{
  "answer": "Machine learning is ...",
  "sources": [
    {
      "source": "example.txt",
      "start": 0,
      "end": 120
    }
  ]
}
```

The response includes the generated answer and metadata identifying the retrieved source chunks. The values above illustrate the response structure.

### Handling Questions Without Relevant Context

If no retrieved chunk meets the configured similarity threshold, the application returns:

```json
"I don't know"
```

This behavior is intended to reduce answers generated without supporting document context.

## Design Decisions

### Local Inference with llama.cpp

Using llama.cpp allows the language model to run locally rather than relying on a hosted inference API. This provides a practical environment for experimenting with LLM integration and local inference.

### In-Memory Vector Store

The project stores embeddings directly in memory instead of introducing an external vector database.

This keeps the retrieval implementation simple and makes the underlying similarity-search process easier to understand. The trade-off is that the document index is rebuilt when the application starts.

### Sentence-Based Chunking with Overlap

Documents are split using sentence boundaries, with overlap between consecutive chunks.

This helps preserve contextual relationships and reduces the likelihood of splitting relevant information across unrelated chunks.

### Similarity Threshold

Retrieved chunks must meet a configured similarity threshold before being used as context.

This provides a basic relevance filter and allows the application to decline questions when the indexed documents do not contain sufficiently relevant information.

### Pre-trained Embeddings

The initial implementation used a hash-based embedding approach as a learning exercise. It was later replaced with `all-MiniLM-L6-v2`, providing semantic vector representations that are more suitable for similarity-based retrieval.

### Pipeline Initialization at Startup

Document loading, chunking, embedding generation, and vector-store construction are performed during application startup rather than on every request.

This avoids repeating the indexing process for each query, at the cost of rebuilding the in-memory index whenever the application restarts.

### Separation of Concerns

The application is divided into components with distinct responsibilities, including document loading, chunking, embedding, retrieval, prompt construction, and LLM communication.

This structure makes the workflow easier to follow, debug, and experiment with without requiring every part of the system to be implemented in a single module.

## Current Limitations

This project is a learning and experimentation implementation, not a production-ready RAG platform.

Some current limitations include:

- **In-memory indexing:** Document embeddings are not persisted and must be rebuilt at startup.
- **Text input:** The document loader currently works with `.txt` files.
- **Single retrieval pipeline:** The application uses a straightforward embedding-and-similarity retrieval approach.
- **Dependency management:** `sentence-transformers` currently needs to be installed separately.
- **API scope:** Only the RAG route is currently mounted. The chat and generate route modules are not exposed through the application.
- **Response consistency:** The successful retrieval response is structured, while the no-retrieval response is currently a plain string.
- **Testing:** The repository does not currently include an automated test suite.

## Project Scope

The primary goal of this project was to understand how the main components of a RAG application work together and to implement them as a modular backend system.

It serves as a practical foundation for experimenting with document processing, semantic retrieval, local language models, and API integration.