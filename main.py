import logging
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from config import settings
from rag_pipeline import RAGPipeline

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


app = FastAPI(
    title="Phase 2 RAG System",
    description="Advanced RAG with hybrid retrieval, reranking, and context compression",
    version="2.0.0"
)

rag = RAGPipeline()


class Document(BaseModel):
    document_id: str
    source: str
    text: str
    metadata: Optional[Dict[str, Any]] = None

class IngestRequest(BaseModel):
    documents: List[Document]

class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    total_chunks: int
    collection_name: str

class UploadResponse(BaseModel):
    status: str
    filename: str
    file_type: str
    document_id: str
    total_chunks: int
    collection_name: str

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)

class ContextMetadata(BaseModel):
    document_id: str
    source: str
    chunk_index: int
    score: float

class Context(BaseModel):
    text: str
    metadata: ContextMetadata

class QueryResponse(BaseModel):
    query: str
    answer: str
    contexts: List[Dict[str, Any]]
    retrieval_count: int
    response_time_ms: int

class HealthResponse(BaseModel):
    status: str
    services: Dict[str, str]


@app.post("/ingest", response_model=IngestResponse)
async def ingest_documents(request: IngestRequest):
    """
    Ingest documents into the vector database via API
    
    Accepts document text as JSON and processes it through chunking,
    embedding generation, and storage in Qdrant
    """
    try:
        documents = [doc.dict() for doc in request.documents]
        result = rag.ingest_documents(documents)
        return result
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=UploadResponse)
async def upload_file(
    file: UploadFile = File(..., description="Document file (PDF, DOCX, TXT, MD)"),
    document_id: Optional[str] = Form(None, description="Optional custom document ID")
):
    """
    Upload and ingest a document file
    
    Supports: PDF, DOCX, TXT, MD
    
    Automatically extracts text, chunks it, generates embeddings,
    and stores in Qdrant vector database
    
    Example:
        curl -X POST "http://localhost:8000/upload" \\
          -F "file=@document.pdf" \\
          -F "document_id=my_custom_id"
    """
    try:
        result = await rag.ingest_file(file, document_id)
        return {
            "status": result["status"],
            "filename": result["filename"],
            "file_type": result["file_type"],
            "document_id": result.get("document_id", document_id or "auto_generated"),
            "total_chunks": result["total_chunks"],
            "collection_name": result["collection_name"]
        }
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"File upload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest):
    """
    Query the RAG system
    
    Retrieves relevant contexts and generates grounded answer using Phase 2 pipeline
    """
    try:
        result = rag.query(request.query)
        return result
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    
    Verifies all services are operational
    """
    try:
        return rag.health_check()
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Phase 2 RAG System API",
        "version": "2.0.0",
        "phase": "Phase 2 - Hybrid Retrieval + Reranking + Compression",
        "features": {
            "hybrid_search": settings.ENABLE_HYBRID_SEARCH,
            "reranking": settings.ENABLE_RERANKING,
            "compression": settings.ENABLE_COMPRESSION
        },
        "endpoints": {
            "ingest": "/ingest (POST) - Ingest documents via JSON",
            "upload": "/upload (POST) - Upload document files (PDF, DOCX, TXT, MD)",
            "query": "/query (POST) - Query the RAG system",
            "health": "/health (GET) - Health check",
            "docs": "/docs (GET) - API documentation"
        },
        "supported_file_types": settings.SUPPORTED_FILE_TYPES,
        "retrieval_config": {
            "dense_weight": settings.DENSE_WEIGHT,
            "sparse_weight": settings.SPARSE_WEIGHT,
            "dedup_threshold": settings.DEDUP_THRESHOLD,
            "redundancy_threshold": settings.REDUNDANCY_THRESHOLD
        }
    }


if __name__ == "__main__":
    import uvicorn
    
    logger.info("Starting Phase 2 RAG System...")
    logger.info(f"Qdrant Collection: {settings.QDRANT_COLLECTION_NAME}")
    logger.info(f"Embedding Model: {settings.EMBEDDING_MODEL}")
    logger.info(f"LLM Endpoint: {settings.HF_SPACE_URL}{settings.HF_SPACE_ENDPOINT}")
    logger.info(f"Chunk Size: {settings.CHUNK_SIZE} tokens, Overlap: {settings.CHUNK_OVERLAP} tokens")
    logger.info(f"Final Top-K: {settings.FINAL_TOP_K}")
    logger.info(f"Supported file types: {settings.SUPPORTED_FILE_TYPES}")
    logger.info(f"Max upload size: {settings.MAX_UPLOAD_SIZE / 1024 / 1024}MB")
    logger.info("Phase 2 Features:")
    logger.info(f"  - Hybrid Search: {settings.ENABLE_HYBRID_SEARCH}")
    logger.info(f"  - Reranking: {settings.ENABLE_RERANKING}")
    logger.info(f"  - Compression: {settings.ENABLE_COMPRESSION}")
    logger.info(f"  - Dense Weight: {settings.DENSE_WEIGHT}, Sparse Weight: {settings.SPARSE_WEIGHT}")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )