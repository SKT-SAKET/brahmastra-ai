import asyncio
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from app.core.logging import logger
from app.rag.vector_store import rag_store
from app.services.llm_service import llm_service

router = APIRouter(prefix="/api/v1/rag", tags=["RAG"])

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB


class RAGQueryRequest(BaseModel):
    question: str | None = Field(default=None, min_length=2, max_length=2000)
    query: str | None = Field(default=None, min_length=2, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)


class RAGQueryResponse(BaseModel):
    answer: str
    sources: list[dict]


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    filename = Path(file.filename or "").name
    ext = Path(filename).suffix.lower()
    if not filename or ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only .pdf, .txt, and .md files are supported.",
        )

    tmp_path = None
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(content) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(status_code=413, detail="File exceeds 15 MB limit.")

        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        chunks_ingested = await asyncio.to_thread(rag_store.ingest_file, tmp_path, filename)
        if chunks_ingested == 0:
            raise HTTPException(status_code=400, detail="No extractable text found in file.")

        return {
            "status": "success",
            "filename": filename,
            "chunks_ingested": chunks_ingested,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Document upload failed: {exc}")
        raise HTTPException(status_code=500, detail="Failed to ingest document.")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@router.get("/documents")
async def list_documents() -> dict:
    try:
        docs = await asyncio.to_thread(rag_store.list_documents)
        return {"total_files": len(docs), "documents": docs}
    except Exception as exc:
        logger.error(f"Listing documents failed: {exc}")
        raise HTTPException(status_code=500, detail="Failed to list documents.")


@router.delete("/documents/{filename}")
async def delete_document(filename: str) -> dict:
    try:
        deleted = await asyncio.to_thread(rag_store.delete_document, filename)
        if deleted == 0:
            raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")
        return {"status": "deleted", "filename": filename, "deleted_chunks": deleted}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Deleting document failed: {exc}")
        raise HTTPException(status_code=500, detail="Failed to delete document.")


@router.post("/query", response_model=RAGQueryResponse)
async def query_documents(request: RAGQueryRequest) -> RAGQueryResponse:
    q = (request.question or request.query or "").strip()
    if len(q) < 2:
        raise HTTPException(status_code=422, detail="Provide 'question' or 'query' (min 2 chars).")

    try:
        retrieved = await asyncio.to_thread(rag_store.search, q, request.top_k)
        if not retrieved:
            return RAGQueryResponse(
                answer="No relevant context found in the knowledge base.",
                sources=[],
            )

        context = "\n\n".join(
            f"Source: {r['source']} (Page {r['page']})\n{r['content']}"
            for r in retrieved
        )
        system_prompt = (
            "Answer the question strictly from the provided document context. "
            "Cite the file name and page number for each fact."
        )
        user_prompt = f"Context:\n{context}\n\nQuestion: {q}"

        answer = await llm_service.generate_response(
            user_prompt=user_prompt,
            system_prompt=system_prompt,
        )
        return RAGQueryResponse(answer=answer, sources=retrieved)
    except Exception as exc:
        logger.error(f"RAG query failed: {exc}")
        raise HTTPException(status_code=500, detail="Failed to query documents.")