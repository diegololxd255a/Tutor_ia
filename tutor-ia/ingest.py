import os
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

DOCS_DIR = Path("./docs")
CHROMA_DIR = "./chroma_db"
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001")
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
BATCH_SIZE = 50
MAX_ATTEMPTS = 5


def find_pdfs() -> list[Path]:
    if not DOCS_DIR.is_dir():
        return []
    return sorted(p for p in DOCS_DIR.rglob("*") if p.suffix.lower() == ".pdf")


def load_pages(pdf_files: list[Path]):
    pages = PyPDFDirectoryLoader(str(DOCS_DIR)).load()
    cleaned = []
    for page in pages:
        if not page.page_content.strip():
            continue
        page.metadata = {
            "source": Path(page.metadata.get("source", "desconocido")).name,
            "page": int(page.metadata.get("page", 0)) + 1,
        }
        cleaned.append(page)

    pages_per_file = Counter(p.metadata["source"] for p in cleaned)
    print(f"\nArchivos cargados ({len(pdf_files)} PDF encontrados):")
    for i, pdf in enumerate(pdf_files, start=1):
        count = pages_per_file.get(pdf.name, 0)
        status = f"{count} páginas con texto" if count else "SIN TEXTO EXTRAÍBLE (¿PDF escaneado?)"
        print(f"  [{i}/{len(pdf_files)}] {pdf.name}: {status}")
    return cleaned


def split_pages(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(pages)

    chunks_per_file = Counter(c.metadata["source"] for c in chunks)
    print("\nFragmentos generados:")
    for name, count in sorted(chunks_per_file.items()):
        print(f"  {name}: {count} fragmentos")
    print(f"  Total: {len(chunks)} fragmentos")
    return chunks


def reset_collection(embeddings) -> Chroma:
    Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings).delete_collection()
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def add_with_retry(store: Chroma, batch) -> None:
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            store.add_documents(batch)
            return
        except Exception as exc:
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 5 * 2**attempt
            print(f"\n  {exc.__class__.__name__}: reintentando en {wait}s ({attempt}/{MAX_ATTEMPTS})")
            time.sleep(wait)


def index_chunks(chunks) -> None:
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    store = reset_collection(embeddings)

    total = len(chunks)
    print(f"\nGenerando embeddings con {EMBEDDING_MODEL} y guardando en {CHROMA_DIR}...")
    for start in range(0, total, BATCH_SIZE):
        add_with_retry(store, chunks[start:start + BATCH_SIZE])
        done = min(start + BATCH_SIZE, total)
        print(f"  Indexados {done}/{total} fragmentos", end="\r", flush=True)
    print(f"\n\nIndexación completa: {total} fragmentos en {CHROMA_DIR}")


def main() -> None:
    if not os.getenv("GOOGLE_API_KEY"):
        sys.exit("Falta GOOGLE_API_KEY. Copia .env.example a .env y completa tu clave.")

    pdf_files = find_pdfs()
    if not pdf_files:
        sys.exit(f"No se encontraron PDFs en {DOCS_DIR.resolve()}. Agrega los documentos del curso y reintenta.")

    pages = load_pages(pdf_files)
    if not pages:
        sys.exit("Ningún PDF contiene texto extraíble.")

    chunks = split_pages(pages)
    index_chunks(chunks)


if __name__ == "__main__":
    main()