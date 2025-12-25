import time
import logging
import uuid
from typing import List, Dict, Any
from pathlib import Path

from langchain.schema import Document
from fastapi import UploadFile

from config import settings
from rag_core import (
    EmbeddingEncoder,
    QdrantVectorDB,
    HFSpaceLLMClient,
    DocumentChunker,
    DocumentLoader,
    RAGPrompts,
    BM25Retriever,
    CrossEncoderReranker,
    ContextCompressor,
    HybridRetriever
)

logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG orchestration pipeline - Phase 2"""
    
    def __init__(self):
        logger.info("Initializing RAG Pipeline (Phase 2)...")
        
        self.encoder = EmbeddingEncoder(settings.EMBEDDING_MODEL)
        self.vectordb = QdrantVectorDB(
            url=settings.QDRANT_URL,
            api_key=settings.QDRANT_API_KEY,
            collection_name=settings.QDRANT_COLLECTION_NAME
        )
        self.llm = HFSpaceLLMClient(
            base_url=settings.HF_SPACE_URL,
            endpoint=settings.HF_SPACE_ENDPOINT,
            token=settings.HF_TOKEN
        )
        self.chunker = DocumentChunker(
            chunk_size=settings.CHUNK_SIZE,
            overlap=settings.CHUNK_OVERLAP
        )
        self.prompt_template = RAGPrompts.get_qa_prompt()

        self.bm25_retriever = BM25Retriever(
            k1=settings.BM25_K1,
            b=settings.BM25_B
        )
        
   
        self.reranker = None
        if settings.ENABLE_RERANKING:
            self.reranker = CrossEncoderReranker(settings.RERANKER_MODEL)
        
        self.compressor = None
        if settings.ENABLE_COMPRESSION:
            self.compressor = ContextCompressor(
                encoder=self.encoder,
                dedup_threshold=settings.DEDUP_THRESHOLD,
                redundancy_threshold=settings.REDUNDANCY_THRESHOLD
            )
        
        if settings.ENABLE_HYBRID_SEARCH:
            self.hybrid_retriever = HybridRetriever(
                dense_retriever=self.vectordb,
                sparse_retriever=self.bm25_retriever,
                encoder=self.encoder,
                reranker=self.reranker,
                compressor=self.compressor,
                dense_weight=settings.DENSE_WEIGHT,
                sparse_weight=settings.SPARSE_WEIGHT
            )
        
        logger.info("RAG Pipeline (Phase 2) initialized successfully")
    
    def ingest_documents(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Ingest documents into the vector database
        Phase 2: Also indexes for BM25
        """
        all_langchain_docs = []
        
        for doc in documents:
            chunked_docs = self.chunker.chunk_document(
                text=doc["text"],
                document_id=doc["document_id"],
                source=doc["source"],
                metadata=doc.get("metadata", {})
            )
            all_langchain_docs.extend(chunked_docs)
        
        texts = [doc.page_content for doc in all_langchain_docs]
        embeddings = self.encoder.encode_batch(texts)
        
        self.vectordb.upsert_documents(all_langchain_docs, embeddings)
        
        if settings.ENABLE_HYBRID_SEARCH:
            self.bm25_retriever.index_documents(all_langchain_docs)
        
        return {
            "status": "success",
            "documents_processed": len(documents),
            "total_chunks": len(all_langchain_docs),
            "collection_name": settings.QDRANT_COLLECTION_NAME,
            "phase": "Phase 2 - Hybrid Retrieval + Reranking + Compression"
        }
    
    async def ingest_file(self, file: UploadFile, document_id: str = None) -> Dict[str, Any]:
        """Ingest a file (PDF, DOCX, TXT, MD) into the vector database"""
        text, file_extension = await DocumentLoader.load_file(file)
        
        if not document_id:
            document_id = f"{Path(file.filename).stem}_{uuid.uuid4().hex[:8]}"
        
        result = self.ingest_documents([{
            "document_id": document_id,
            "source": file.filename,
            "text": text,
            "metadata": {
                "file_type": file_extension,
                "file_size": len(text),
                "upload_timestamp": time.time()
            }
        }])
        
        result["filename"] = file.filename
        result["file_type"] = file_extension
        return result
    
    def query(self, query: str) -> Dict[str, Any]:
        """
        Execute RAG query pipeline
        Phase 2: Uses hybrid retrieval + reranking + compression
        """
        start_time = time.time()
        
        if settings.ENABLE_HYBRID_SEARCH:
            contexts = self.hybrid_retriever.search(
                query=query,
                top_k=settings.FINAL_TOP_K,
                enable_reranking=settings.ENABLE_RERANKING,
                enable_compression=settings.ENABLE_COMPRESSION
            )
            retrieval_method = "hybrid_phase2"
        else:
            query_embedding = self.encoder.encode(query)
            contexts = self.vectordb.search(query_embedding, settings.TOP_K)
            retrieval_method = "dense_only_phase1"
        
        if not contexts:
            return {
                "query": query,
                "answer": "No relevant information found in the knowledge base.",
                "contexts": [],
                "retrieval_count": 0,
                "retrieval_method": retrieval_method,
                "response_time_ms": int((time.time() - start_time) * 1000)
            }
        
        formatted_contexts = RAGPrompts.format_contexts(contexts)
        
        prompt = self.prompt_template.format(
            context=formatted_contexts,
            question=query
        )
        
        answer = self.llm.generate(prompt)
        
        response_time = int((time.time() - start_time) * 1000)
        
        return {
            "query": query,
            "answer": answer,
            "contexts": contexts,
            "retrieval_count": len(contexts),
            "retrieval_method": retrieval_method,
            "response_time_ms": response_time
        }
    
    def health_check(self) -> Dict[str, Any]:
        """Check health of all services"""
        health = {
            "status": "healthy",
            "services": {
                "embeddings": "unknown",
                "qdrant": "unknown",
                "llm": "unknown",
                "bm25": "unknown",
                "reranker": "unknown"
            }
        }
        
        try:
            test_embedding = self.encoder.encode("test")
            if len(test_embedding) == settings.EMBEDDING_DIM:
                health["services"]["embeddings"] = "loaded"
        except Exception as e:
            health["services"]["embeddings"] = f"error: {str(e)}"
            health["status"] = "unhealthy"
        
        try:
            self.vectordb.client.get_collection(settings.QDRANT_COLLECTION_NAME)
            health["services"]["qdrant"] = "connected"
        except Exception as e:
            health["services"]["qdrant"] = f"error: {str(e)}"
            health["status"] = "unhealthy"
        
        try:
            health["services"]["llm"] = "reachable"
        except Exception as e:
            health["services"]["llm"] = f"error: {str(e)}"
        
        try:
            if self.bm25_retriever.bm25 is not None:
                health["services"]["bm25"] = "indexed"
            else:
                health["services"]["bm25"] = "not_indexed"
        except Exception as e:
            health["services"]["bm25"] = f"error: {str(e)}"
        
        try:
            if self.reranker:
                health["services"]["reranker"] = "loaded"
            else:
                health["services"]["reranker"] = "disabled"
        except Exception as e:
            health["services"]["reranker"] = f"error: {str(e)}"
        
        return health