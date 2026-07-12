"""One-time ingestion: chunk the lesson corpus, embed each chunk, store in Chroma.

Run whenever the lesson corpus changes: `uv run src/course_qa_agent/ingest.py`.
Separate from phase2_cli.py (query time) — see mental-model-ingestion-rev-2.jpeg /
phase2-concepts.md for why these are two scripts, not one.
"""

import re
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LESSON_CORPUS = Path.home() / "Projects" / "LLM-CODING-COURSE" / "docs"
CHROMA_PATH = Path(__file__).parent.parent.parent / ".chroma"
EMBEDDING_MODEL = "text-embedding-3-small"

_client: OpenAI | None = None


def get_client() -> OpenAI:
    """Lazy-init so importing this module (e.g. in tests) has no side effects."""
    global _client
    if _client is None:
        _client = OpenAI()
    return _client


def find_lesson_files() -> list[Path]:
    """File-walk docs/lesson-*/ for every .md file. Naming is inconsistent across
    lessons (lesson-1.md vs lesson-8-plan.md vs none at all) so we don't assume a
    specific filename — just grab every .md under each lesson-N/ folder."""
    return sorted(LESSON_CORPUS.glob("lesson-*/*.md"))


def lesson_number_from_path(path: Path) -> int:
    match = re.match(r"lesson-(\d+)", path.parent.name)
    return int(match.group(1))


def chunk_files(files: list[Path]) -> list[dict]:
    """One chunk per file (resolved chunking strategy, see 03-task-plan.md)."""
    chunks = []
    for file in files:
        text = file.read_text().strip()
        if not text:
            continue
        chunks.append(
            {
                "text": text,
                "metadata": {
                    "lesson_number": lesson_number_from_path(file),
                    "filename": file.name,
                },
            }
        )
    return chunks


def embed_chunks(chunks: list[dict]) -> list[list[float]]:
    response = get_client().embeddings.create(
        model=EMBEDDING_MODEL,
        input=[c["text"] for c in chunks],
    )
    return [item.embedding for item in response.data]


def store_chunks(chunks: list[dict], vectors: list[list[float]]) -> None:
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = chroma_client.get_or_create_collection("lessons")

    collection.upsert(
        ids=[f"{c['metadata']['lesson_number']}-{c['metadata']['filename']}" for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )


def main() -> None:
    files = find_lesson_files()
    print(f"Found {len(files)} files across the lesson corpus.")

    chunks = chunk_files(files)
    print(f"Built {len(chunks)} chunks.")

    vectors = embed_chunks(chunks)
    print(f"Embedded {len(vectors)} chunks via {EMBEDDING_MODEL}.")

    store_chunks(chunks, vectors)
    print(f"Stored chunks + vectors + metadata in Chroma at {CHROMA_PATH}.")


if __name__ == "__main__":
    main()
