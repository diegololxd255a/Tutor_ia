import functools
import os
import time
from pathlib import Path
from typing import Callable

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 50
MAX_ATTEMPTS = 5
TOP_K = 4

ProgressCallback = Callable[[int, int], None]


@functools.lru_cache(maxsize=1)
def _client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


@functools.lru_cache(maxsize=1)
def _embeddings():
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def collection_name(conv_id: str) -> str:
    return f"chat_{conv_id}"


def _collection(conv_id: str):
    return _client().get_or_create_collection(collection_name(conv_id))


def _store(conv_id: str) -> Chroma:
    return Chroma(
        client=_client(),
        collection_name=collection_name(conv_id),
        embedding_function=_embeddings(),
    )


def get_retriever(conv_id: str):
    return _store(conv_id).as_retriever(search_kwargs={"k": TOP_K})


def _add_with_retry(store: Chroma, batch) -> None:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            store.add_documents(batch)
            return
        except Exception:
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(5 * 2**attempt)


def index_pdf(conv_id: str, pdf_path: Path, on_progress: ProgressCallback | None = None) -> dict:
    pages = [p for p in PyPDFLoader(str(pdf_path)).load() if p.page_content.strip()]
    if not pages:
        raise ValueError("El PDF no tiene texto extraíble (¿está escaneado?).")

    for page in pages:
        page.metadata = {
            "source": pdf_path.name,
            "page": int(page.metadata.get("page", 0)) + 1,
        }

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(pages)

    store = _store(conv_id)
    _collection(conv_id).delete(where={"source": pdf_path.name})

    total = len(chunks)
    for start in range(0, total, BATCH_SIZE):
        _add_with_retry(store, chunks[start:start + BATCH_SIZE])
        if on_progress:
            on_progress(min(start + BATCH_SIZE, total), total)

    return {"name": pdf_path.name, "pages": len(pages), "chunks": total}


def remove_document(conv_id: str, name: str) -> None:
    _collection(conv_id).delete(where={"source": name})


def drop_index(conv_id: str) -> None:
    try:
        _client().delete_collection(collection_name(conv_id))
    except Exception:
        pass