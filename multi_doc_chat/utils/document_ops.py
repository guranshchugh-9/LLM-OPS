from __future__ import annotations
from pathlib import Path
from typing import Iterable, List
from langchain.schema import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from multi_doc_chat.logger import GLOBAL_LOGGER as log
from multi_doc_chat.exception.custom_exception import DocumentPortalException
try:
    from fastapi import UploadFile
except Exception:
    # FastAPI is an optional dependency for the file-adapter helper.
    # Provide a lightweight stand-in for type compatibility when FastAPI
    # isn't installed so importing this module doesn't crash.
    UploadFile = object

from typing import Optional, Tuple, Any

# Embeddings, text splitters and vectorstore used in the notebook
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def load_documents(paths: Iterable[Path]) -> List[Document]:
    """Load docs using appropriate loader based on extension."""
    docs: List[Document] = []
    try:
        for p in paths:
            ext = p.suffix.lower()
            if ext == ".pdf":
                loader = PyPDFLoader(str(p))
            elif ext == ".docx":
                loader = Docx2txtLoader(str(p))
            elif ext == ".txt":
                loader = TextLoader(str(p), encoding="utf-8")
            else:
                log.warning("Unsupported extension skipped", path=str(p))
                continue
            docs.extend(loader.load())
        log.info("Documents loaded", count=len(docs))
        return docs
    except Exception as e:
        log.error("Failed loading documents", error=str(e))
        raise DocumentPortalException("Error loading documents", e) from e
    

class FastAPIFileAdapter:
    """Adapt FastAPI UploadFile to a simple object with .name and .getbuffer()."""
    def __init__(self, uf: Any):
        self._uf = uf
        # support both FastAPI UploadFile and simple file-like objects
        self.name = getattr(uf, "filename", None) or getattr(uf, "name", "file")

    def getbuffer(self) -> bytes:
        self._uf.file.seek(0)
        return self._uf.file.read()


# ---- Helpers taken / adapted from notebook/rag.ipynb ----
def get_local_embeddings(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    device: str = "cpu",
):
    """Return a HuggingFaceEmbeddings instance matching the notebook setup.

    - model_name: model used in notebook
    - device: 'cpu' or 'cuda'
    """
    try:
        emb = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        log.info("Local embedding model created", model_name=model_name, device=device)
        return emb
    except Exception as e:
        log.error("Failed creating embeddings", error=str(e))
        raise DocumentPortalException("Error creating embeddings", e) from e


def split_documents(documents: List[Document], chunk_size: int = 200, chunk_overlap: int = 20) -> List[Document]:
    """Split documents into chunks using the RecursiveCharacterTextSplitter (notebook settings).

    Returns a list of Document objects (chunks).
    """
    try:
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        chunks = splitter.split_documents(documents)
        log.info("Documents split into chunks", original=len(documents), chunks=len(chunks))
        return chunks
    except Exception as e:
        log.error("Failed splitting documents", error=str(e))
        raise DocumentPortalException("Error splitting documents", e) from e


def build_faiss_index(documents: List[Document], embeddings: Optional[HuggingFaceEmbeddings] = None) -> FAISS:
    """Create a FAISS vectorstore from the provided documents and embeddings.

    If embeddings is None, we create the default local embeddings matching the notebook.
    """
    try:
        if embeddings is None:
            embeddings = get_local_embeddings()
        vectorstore = FAISS.from_documents(documents, embeddings)
        log.info("FAISS vectorstore built", docs=len(documents))
        return vectorstore
    except Exception as e:
        log.error("Failed building FAISS index", error=str(e))
        raise DocumentPortalException("Error building FAISS index", e) from e


def create_retriever(vectorstore: FAISS, k: int = 4):
    """Return a retriever configured the same way as in the notebook (k results).
    """
    try:
        retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        log.info("Retriever created", k=k)
        return retriever
    except Exception as e:
        log.error("Failed creating retriever", error=str(e))
        raise DocumentPortalException("Error creating retriever", e) from e


def ingest_and_build(paths: Iterable[Path], *, chunk_size: int = 200, chunk_overlap: int = 20, k: int = 4, device: str = "cpu") -> Tuple[FAISS, object]:
    """Convenience function to load documents, split, create embeddings, build FAISS and return (vectorstore, retriever).

    Returns (vectorstore, retriever).
    """
    try:
        docs = load_documents(paths)
        if not docs:
            log.warning("No documents to ingest")
            return None, None

        chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        embeddings = get_local_embeddings(device=device)
        vectorstore = build_faiss_index(chunks, embeddings=embeddings)
        retriever = create_retriever(vectorstore, k=k)
        log.info("Ingested and built retriever", docs=len(docs), chunks=len(chunks))
        return vectorstore, retriever
    except Exception as e:
        log.error("Failed ingest_and_build", error=str(e))
        raise

# ---------------------------------------------------------