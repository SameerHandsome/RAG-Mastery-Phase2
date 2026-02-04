# Phase 2 RAG System

Advanced Retrieval-Augmented Generation (RAG) system with hybrid retrieval, cross-encoder reranking, and context compression capabilities.

## Overview

This is a production-ready RAG system built with FastAPI that enables semantic search and question-answering over your document collections. The system combines dense vector search (via Qdrant) with sparse lexical search (BM25) and applies intelligent reranking and deduplication to deliver highly relevant answers.

### Key Features

- **Hybrid Retrieval**: Combines dense (semantic) and sparse (keyword-based) search for improved recall
- **Cross-Encoder Reranking**: Re-scores retrieved documents using a more accurate cross-encoder model
- **Context Compression**: Removes duplicate and redundant information before generation
- **Multi-Format Support**: Ingests PDF, DOCX, TXT, and Markdown files
- **Vector Database**: Uses Qdrant Cloud for scalable vector storage
- **Configurable Pipeline**: Toggle features on/off via environment variables

## Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Application                     │
│                         (main.py)                            │
└────────────┬────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────┐
│                      RAG Pipeline                            │
│                    (rag_pipeline.py)                         │
│                                                              │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐  │
│  │   Ingestion  │  │   Retrieval  │  │   Generation    │  │
│  └──────────────┘  └──────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────────┐
│                     Core Components                          │
│                      (rag_core.py)                           │
│                                                              │
│  ┌──────────────────┐  ┌───────────────────┐               │
│  │ EmbeddingEncoder │  │ QdrantVectorDB    │               │
│  │ (SentenceTransf) │  │ (Vector Storage)  │               │
│  └──────────────────┘  └───────────────────┘               │
│                                                              │
│  ┌──────────────────┐  ┌───────────────────┐               │
│  │ BM25Retriever    │  │ HybridRetriever   │               │
│  │ (Sparse Search)  │  │ (Fusion Logic)    │               │
│  └──────────────────┘  └───────────────────┘               │
│                                                              │
│  ┌──────────────────┐  ┌───────────────────┐               │
│  │ CrossEncoderRR   │  │ ContextCompressor │               │
│  │ (Reranking)      │  │ (Dedup/Redundancy)│               │
│  └──────────────────┘  └───────────────────┘               │
│                                                              │
│  ┌──────────────────┐  ┌───────────────────┐               │
│  │ DocumentChunker  │  │ HFSpaceLLMClient  │               │
│  │ (Text Splitting) │  │ (Answer Gen)      │               │
│  └──────────────────┘  └───────────────────┘               │
└─────────────────────────────────────────────────────────────┘
```

### Logic Flow

#### 1. Document Ingestion Flow

```
Upload File (PDF/DOCX/TXT/MD)
    │
    ▼
DocumentLoader.load_file()
    │ (Extracts text from file)
    ▼
DocumentChunker.chunk_document()
    │ (Splits into 512-token chunks with 50-token overlap)
    ▼
EmbeddingEncoder.encode_batch()
    │ (Generates 384-dim embeddings using all-MiniLM-L6-v2)
    ▼
QdrantVectorDB.upsert_documents()
    │ (Stores vectors in Qdrant Cloud with COSINE distance)
    ▼
BM25Retriever.index_documents()
    │ (Builds BM25 index for sparse retrieval)
    ▼
Success Response
```

#### 2. Query Flow (Phase 2 - Hybrid Pipeline)

```
User Query
    │
    ▼
┌───────────────────────────────────────────┐
│         Parallel Retrieval                │
│                                           │
│  Dense (Vector Search)  │  Sparse (BM25) │
│     Qdrant top-20       │    top-20      │
└───────────┬───────────────────────┬───────┘
            │                       │
            └───────────┬───────────┘
                        ▼
            Result Fusion (Weighted Combination)
            Dense Weight: 0.7 | Sparse Weight: 0.3
                        │
                        ▼
            CrossEncoderReranker.rerank()
            (Re-scores using ms-marco-MiniLM-L-6-v2)
            Returns top-10
                        │
                        ▼
            ContextCompressor.compress()
            │
            ├─► Deduplication (removes exact duplicates)
            │
            └─► Redundancy Removal (removes similar chunks >85% similarity)
                        │
                        ▼
            Final top-5 contexts
                        │
                        ▼
            RAGPrompts.format_contexts()
            (Formats as numbered documents)
                        │
                        ▼
            HFSpaceLLMClient.generate()
            (Calls HuggingFace Space LLM with prompt)
                        │
                        ▼
            Answer + Contexts + Metadata
```

## Tech Stack

### Core Framework
- **FastAPI**: Modern async web framework for API endpoints
- **Uvicorn**: ASGI server for production deployment
- **Pydantic**: Data validation and settings management

### Machine Learning & NLP
- **sentence-transformers** (2.3.1): Embedding generation and cross-encoder reranking
  - Embedding model: `all-MiniLM-L6-v2` (384 dimensions)
  - Reranker model: `ms-marco-MiniLM-L-6-v2`
- **transformers** (4.36.0): HuggingFace transformer models
- **torch** (2.2.0): PyTorch backend for models
- **rank-bm25** (0.2.2): BM25 sparse retrieval algorithm
- **scikit-learn** (1.3.2): Cosine similarity calculations for redundancy detection

### Vector Database
- **qdrant-client** (1.7.0): Qdrant Cloud vector database client
  - Distance metric: COSINE
  - HNSW indexing (M=16, ef_construct=100)

### Document Processing
- **langchain-core** (0.1.10) & **langchain** (0.1.0): Document schemas and text splitting
  - `RecursiveCharacterTextSplitter` for intelligent chunking
- **PyPDF2** (3.0.1): PDF text extraction
- **docx2txt** (0.8): DOCX text extraction

### Utilities
- **requests** (2.31.0): HTTP client for LLM API calls
- **python-dotenv** (1.0.0): Environment variable management
- **python-multipart** (0.0.6): File upload handling

## Installation & Setup

### Prerequisites
- Python 3.8+
- Qdrant Cloud account (or local Qdrant instance)
- HuggingFace Space with LLM endpoint (or compatible API)

### Step 1: Clone and Install Dependencies

```bash
# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables

Create a `.env` file in the project root:

```env
# Qdrant Configuration
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=documents

# HuggingFace Space Configuration
HF_SPACE_URL=https://your-space.hf.space
HF_SPACE_ENDPOINT=/generate
HF_TOKEN=your_hf_token  # Optional

# Chunking Configuration
CHUNK_SIZE=512
CHUNK_OVERLAP=50
TOP_K=5

# Phase 2 Features (enable/disable)
ENABLE_HYBRID_SEARCH=True
ENABLE_RERANKING=True
ENABLE_COMPRESSION=True
```

### Step 3: Run the Server

```bash
# Development
uvicorn main:app --reload --host 0.0.0.0 --port 8000

# Production
python main.py
```

The API will be available at `http://localhost:8000`

## API Usage

### 1. Upload a Document

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@document.pdf" \
  -F "document_id=my_custom_id"
```

**Response:**
```json
{
  "status": "success",
  "filename": "document.pdf",
  "file_type": ".pdf",
  "document_id": "my_custom_id",
  "total_chunks": 42,
  "collection_name": "documents"
}
```

### 2. Ingest Documents via JSON

```bash
curl -X POST "http://localhost:8000/ingest" \
  -H "Content-Type: application/json" \
  -d '{
    "documents": [
      {
        "document_id": "doc1",
        "source": "manual.txt",
        "text": "This is the content of my document...",
        "metadata": {"author": "John Doe"}
      }
    ]
  }'
```

### 3. Query the System

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the main features of the product?"
  }'
```

**Response:**
```json
{
  "query": "What are the main features of the product?",
  "answer": "Based on the documentation, the main features include...",
  "contexts": [
    {
      "text": "The product offers three key features...",
      "metadata": {
        "document_id": "doc1",
        "source": "manual.txt",
        "chunk_index": 5,
        "score": 0.89,
        "fusion_score": 0.85,
        "rerank_score": 0.92
      }
    }
  ],
  "retrieval_count": 5,
  "retrieval_method": "hybrid_phase2",
  "response_time_ms": 1247
}
```

### 4. Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "services": {
    "embeddings": "loaded",
    "qdrant": "connected",
    "llm": "reachable",
    "bm25": "indexed",
    "reranker": "loaded"
  }
}
```

### 5. API Documentation

Visit `http://localhost:8000/docs` for interactive Swagger UI documentation.

## Configuration Options

### Retrieval Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CHUNK_SIZE` | 512 | Token size for document chunks |
| `CHUNK_OVERLAP` | 50 | Overlap between consecutive chunks |
| `TOP_K` | 5 | Final number of contexts to return |
| `HYBRID_TOP_K` | 20 | Initial retrieval size for fusion |

### Hybrid Search Weights

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DENSE_WEIGHT` | 0.7 | Weight for vector search scores |
| `SPARSE_WEIGHT` | 0.3 | Weight for BM25 scores |

### BM25 Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BM25_K1` | 1.5 | Term frequency saturation parameter |
| `BM25_B` | 0.75 | Length normalization parameter |

### Reranking Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ENABLE_RERANKING` | True | Enable cross-encoder reranking |
| `RERANKER_MODEL` | ms-marco-MiniLM-L-6-v2 | Cross-encoder model |
| `RERANK_TOP_K` | 10 | Number of results after reranking |

### Compression Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ENABLE_COMPRESSION` | True | Enable context compression |
| `DEDUP_THRESHOLD` | 0.95 | Similarity threshold for exact deduplication |
| `REDUNDANCY_THRESHOLD` | 0.85 | Similarity threshold for redundancy removal |
| `FINAL_TOP_K` | 5 | Final number of compressed contexts |

### Vector Database (Qdrant)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `EMBEDDING_DIM` | 384 | Dimension of embedding vectors |
| `HNSW_M` | 16 | HNSW graph connectivity |
| `HNSW_EF_CONSTRUCT` | 100 | HNSW index construction quality |
| `QDRANT_TIMEOUT` | 10 | Timeout for Qdrant operations (seconds) |

### File Upload

| Parameter | Default | Description |
|-----------|---------|-------------|
| `MAX_UPLOAD_SIZE` | 10 MB | Maximum file upload size |
| `SUPPORTED_FILE_TYPES` | [.pdf, .docx, .txt, .md] | Allowed file extensions |

## Supported File Types

- **PDF** (.pdf): Extracted using PyPDF2
- **DOCX** (.docx): Extracted using docx2txt
- **Text** (.txt): Direct text loading
- **Markdown** (.md): Direct text loading

Files are automatically detected by extension and processed accordingly.

## Pipeline Phases

### Phase 1 (Baseline)
- Dense vector retrieval only
- Direct embedding search in Qdrant
- Top-K results returned

### Phase 2 (Advanced - Current Implementation)
- **Hybrid retrieval**: Dense + Sparse (BM25)
- **Weighted fusion**: Configurable weights for combining scores
- **Cross-encoder reranking**: More accurate relevance scoring
- **Context compression**:
  - Exact deduplication
  - Semantic redundancy removal
- **Optimized context delivery**: Only the most relevant, non-redundant chunks

## How It Works

### Document Processing

1. **File Upload**: User uploads PDF/DOCX/TXT/MD file
2. **Text Extraction**: File-type-specific extractors pull raw text
3. **Chunking**: `RecursiveCharacterTextSplitter` breaks text into 512-token chunks with 50-token overlap
4. **Embedding**: Each chunk is embedded using `all-MiniLM-L6-v2` (384 dimensions)
5. **Storage**: 
   - Vectors stored in Qdrant with COSINE distance metric
   - Text indexed in BM25 for sparse retrieval
6. **Metadata**: Document ID, source, chunk index stored with each vector

### Query Processing

1. **Query Received**: User submits natural language question
2. **Parallel Retrieval**:
   - **Dense**: Query embedded and searched in Qdrant (top-20)
   - **Sparse**: BM25 lexical search (top-20)
3. **Fusion**: Results combined with weighted scores (0.7 dense + 0.3 sparse)
4. **Reranking**: Cross-encoder re-scores fused results for better accuracy (top-10)
5. **Compression**:
   - Remove exact duplicates
   - Remove semantically redundant chunks (>85% similar)
6. **Final Selection**: Top-5 most relevant, diverse contexts
7. **Prompt Construction**: Contexts formatted into numbered documents
8. **LLM Generation**: HuggingFace Space LLM generates grounded answer
9. **Response**: Answer returned with context metadata and timing info

### Deduplication & Redundancy Logic

**Deduplication** (threshold: 0.95):
- Removes chunks with identical or near-identical text
- Keeps the version with highest score

**Redundancy Removal** (threshold: 0.85):
- Computes cosine similarity between embeddings
- If two chunks are >85% similar, keeps only the higher-scoring one
- Ensures diverse information in final context

## Performance Characteristics

- **Embedding Generation**: ~10-50ms per query (batch optimized)
- **Vector Search**: ~50-200ms (depends on collection size)
- **BM25 Search**: ~20-100ms (in-memory)
- **Reranking**: ~100-300ms for 20 pairs
- **LLM Generation**: ~2-10s (depends on HF Space performance)
- **Total Query Time**: Typically 1-3 seconds end-to-end

## Logging

All components use Python's `logging` module:

```python
# Log levels
INFO: Normal operations
ERROR: Failures and exceptions
```

Logs include:
- Model loading status
- Document ingestion metrics
- Retrieval step timings
- LLM API calls
- Error tracebacks

## Error Handling

- **File Upload**: Validates file type and size
- **LLM Timeout**: 80-second timeout with HTTP 504 on failure
- **Qdrant Errors**: Automatic collection creation, connection retries
- **Missing Context**: Returns "No relevant information found" message
- **Invalid Queries**: Pydantic validation with clear error messages

## Extension Points

### Adding New Document Types

Edit `DocumentLoader.load_file()` in `rag_core.py`:

```python
elif file_extension == ".html":
    from bs4 import BeautifulSoup
    content = await file.read()
    soup = BeautifulSoup(content, 'html.parser')
    text = soup.get_text()
```

### Using Different Embedding Models

Update `config.py`:

```python
EMBEDDING_MODEL: str = "sentence-transformers/all-mpnet-base-v2"
EMBEDDING_DIM: int = 768  # Must match model output
```

### Custom Reranker

Update `config.py`:

```python
RERANKER_MODEL: str = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
```

### Adjusting Retrieval Strategy

Modify weights in `.env`:

```env
DENSE_WEIGHT=0.5
SPARSE_WEIGHT=0.5
```

Or disable hybrid search entirely:

```env
ENABLE_HYBRID_SEARCH=False
```

## Troubleshooting

### Issue: "Collection not found"
**Solution**: Collection is auto-created on first ingestion. Ensure Qdrant credentials are correct.

### Issue: "LLM timeout"
**Solution**: Increase `LLM_TIMEOUT` in config or check HuggingFace Space availability.

### Issue: "BM25 not indexed"
**Solution**: Ingest at least one document. BM25 index is built during ingestion.

### Issue: Poor retrieval quality
**Solutions**:
- Enable reranking: `ENABLE_RERANKING=True`
- Adjust fusion weights: Try `DENSE_WEIGHT=0.5, SPARSE_WEIGHT=0.5`
- Increase initial retrieval: `HYBRID_TOP_K=30`
- Reduce chunk size: `CHUNK_SIZE=256` for more granular chunks

### Issue: Redundant contexts in results
**Solutions**:
- Enable compression: `ENABLE_COMPRESSION=True`
- Lower redundancy threshold: `REDUNDANCY_THRESHOLD=0.75`

## Security Considerations

- **API Keys**: Never commit `.env` file to version control
- **File Uploads**: Max size enforced (10MB default)
- **Input Validation**: Pydantic models validate all inputs
- **LLM Prompt Injection**: System uses structured prompts with clear instructions

## Future Enhancements

Potential improvements not yet implemented:

- Multi-modal support (images, tables)
- Query expansion and reformulation
- Caching layer for frequent queries
- Asynchronous document ingestion
- User authentication and rate limiting
- Metadata filtering in retrieval
- Document update/delete endpoints
- Streaming LLM responses
- Fine-tuned domain-specific models

## License

Not specified in the codebase.

## Project Structure

```
.
├── config.py              # Configuration and settings management
├── main.py                # FastAPI application and API endpoints
├── rag_pipeline.py        # High-level RAG orchestration
├── rag_core.py            # Core components (embeddings, retrieval, reranking)
├── requirements.txt       # Python dependencies
└── .env                   # Environment variables (create this)
```

## Summary

This is a sophisticated RAG system that goes beyond basic vector search by implementing a multi-stage retrieval pipeline. The hybrid approach combines the semantic understanding of dense embeddings with the precision of lexical matching, while reranking and compression ensure only the most relevant and diverse contexts are used for answer generation. The system is designed to be configurable, allowing you to toggle features and tune parameters based on your specific use case.
