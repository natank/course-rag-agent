"""Phase 3: same ingestion pipeline as ingest.py, rebuilt on LangChain primitives.

Same decisions as Phase 2 (see phase3-concepts.md for the function-by-function
mapping): one chunk per file, OpenAI embeddings, persisted to the same .chroma/
directory. Only the plumbing changes — LangChain still calls OpenAI to embed and
Chroma to store, it just standardizes the interface.
"""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

LESSON_CORPUS = Path.home() / "Projects" / "LLM-CODING-COURSE" / "docs"
CHROMA_PATH = Path(__file__).parent.parent.parent / ".chroma_langchain"
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "lessons"


def load_lesson_documents():
    """Loader equivalent of find_lesson_files() + chunk_files() in ingest.py: one
    Document per .md file, same one-chunk-per-file decision, LangChain's Document
    shape (page_content + metadata) instead of the hand-rolled dict."""
    loader = DirectoryLoader(
        str(LESSON_CORPUS),
        glob="lesson-*/*.md",
        loader_cls=TextLoader,
        show_progress=False,
    )
    docs = loader.load()

    for doc in docs:
        path = Path(doc.metadata["source"])
        doc.metadata = {
            "lesson_number": lesson_number_from_path(path),
            "filename": path.name,
        }
        doc.page_content = doc.page_content.strip()

    return [doc for doc in docs if doc.page_content]


def lesson_number_from_path(path: Path) -> int:
    import re

    match = re.match(r"lesson-(\d+)", path.parent.name)
    return int(match.group(1))


def build_vectorstore(docs) -> Chroma:
    """Equivalent of embed_chunks() + store_chunks() combined: embeds every document
    via OpenAI and writes (text, vector, metadata) to Chroma, in one call."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_PATH),
    )


def main() -> None:
    docs = load_lesson_documents()
    print(f"Loaded {len(docs)} documents (one chunk per file) via DirectoryLoader.")

    build_vectorstore(docs)
    print(f"Embedded and stored {len(docs)} documents in Chroma at {CHROMA_PATH}.")


if __name__ == "__main__":
    main()
