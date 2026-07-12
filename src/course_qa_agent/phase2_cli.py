"""Phase 2: retrieval-augmented CLI. Same script -> prompt -> Anthropic API -> answer
flow as phase1_cli.py, but the hardcoded context is replaced by real retrieval:
embed the question, find the top-k closest chunks in Chroma, use those as context.
See mental-model-retreival-rev-3.jpeg for the diagram this implements.
"""

import argparse
from pathlib import Path

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

CHROMA_PATH = Path(__file__).parent.parent.parent / ".chroma"
EMBEDDING_MODEL = "text-embedding-3-small"
TOP_K = 3

_openai_client: OpenAI | None = None
_anthropic_client: Anthropic | None = None
_collection = None


def get_openai_client() -> OpenAI:
    """Lazy-init so importing this module (e.g. in tests) has no side effects."""
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def get_anthropic_client() -> Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = Anthropic()
    return _anthropic_client


def get_collection():
    global _collection
    if _collection is None:
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        _collection = chroma_client.get_or_create_collection("lessons")
    return _collection


def embed_question(question: str) -> list[float]:
    response = get_openai_client().embeddings.create(model=EMBEDDING_MODEL, input=[question])
    return response.data[0].embedding


def retrieve(question: str, k: int = TOP_K) -> tuple[list[str], list[dict]]:
    query_vector = embed_question(question)
    results = get_collection().query(query_embeddings=[query_vector], n_results=k)
    return results["documents"][0], results["metadatas"][0]


def ask(question: str) -> tuple[str, list[dict]]:
    chunks, metadatas = retrieve(question)
    context = "\n\n---\n\n".join(
        f"[Lesson {m['lesson_number']}, {m['filename']}]\n{text}"
        for text, m in zip(chunks, metadatas)
    )

    response = get_anthropic_client().messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    return response.content[0].text, metadatas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2: RAG-backed course Q&A CLI")
    parser.add_argument("question", help="Question to ask about the course")
    args = parser.parse_args()

    answer, cited = ask(args.question)
    print(answer)
    print("\nCited:")
    for m in cited:
        print(f"  - Lesson {m['lesson_number']}: {m['filename']}")
