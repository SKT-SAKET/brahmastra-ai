import os
from collections import Counter
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.logging import logger

CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "/tmp/chroma_db" if os.getenv("VERCEL") else str(Path(__file__).resolve().parents[2] / "chroma_db"))


class LocalEmbeddings(Embeddings):
    """Uses fastembed directly, falling back to ChromaDB's built-in ONNX embeddings."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=model_name)
            self._mode = "fastembed"
            logger.info(f"[Embeddings] Loaded FastEmbed directly ({model_name}).")
        except Exception as exc:
            logger.warning(f"[Embeddings] FastEmbed unavailable ({exc}); using Chroma default ONNX embeddings.")
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._model = DefaultEmbeddingFunction()
            self._mode = "chroma_default"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._mode == "fastembed":
            return [vec.tolist() for vec in self._model.embed(texts)]
        return [list(map(float, vec)) for vec in self._model(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class RAGVectorStore:
    def __init__(self) -> None:
        self.embeddings = LocalEmbeddings(model_name="BAAI/bge-small-en-v1.5")
        self.vector_db = Chroma(
            collection_name="brahmastra_docs",
            persist_directory=CHROMA_DIR,
            embedding_function=self.embeddings,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
        )

    def ingest_file(self, file_path: str, filename: str) -> int:
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            pages = PyPDFLoader(file_path).load()
        elif ext in (".txt", ".md"):
            raw_text = Path(file_path).read_text(encoding="utf-8", errors="ignore").strip()
            pages = [Document(page_content=raw_text, metadata={"page": 0})] if raw_text else []
        else:
            raise ValueError(f"Unsupported file type: {ext}")

        chunks = self.splitter.split_documents(pages)
        if not chunks:
            return 0

        self.delete_document(filename)

        for chunk in chunks:
            chunk.metadata["source_file"] = filename
            chunk.metadata.setdefault("page", 0)

        self.vector_db.add_documents(chunks)
        logger.info(f"Ingested '{filename}' into ChromaDB ({len(chunks)} chunks).")
        return len(chunks)

    def ingest_pdf(self, file_path: str, filename: str) -> int:
        return self.ingest_file(file_path, filename)

    def list_documents(self) -> list[dict]:
        data = self.vector_db.get(include=["metadatas"])
        counts = Counter(
            (meta or {}).get("source_file", "unknown")
            for meta in (data.get("metadatas") or [])
        )
        return [
            {"filename": name, "chunks": count}
            for name, count in sorted(counts.items())
        ]

    def delete_document(self, filename: str) -> int:
        data = self.vector_db.get(where={"source_file": filename})
        ids = data.get("ids") or []
        if ids:
            self.vector_db.delete(ids=ids)
            logger.info(f"Deleted '{filename}' from ChromaDB ({len(ids)} chunks).")
        return len(ids)

    def search(self, query: str, k: int = 4) -> list[dict]:
        results = self.vector_db.similarity_search(query, k=k)
        return [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source_file", "unknown"),
                "page": int(doc.metadata.get("page", 0)) + 1,
            }
            for doc in results
        ]


rag_store = RAGVectorStore()