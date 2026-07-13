"""Phase 3: same retrieval-augmented CLI as phase2_cli.py, rebuilt on LangChain
primitives (a retriever + a chain, instead of hand-rolled retrieve() + ask()).

Verification bar (per 03-task-plan.md): must answer the same test questions as
phase2_cli.py with equivalent citation quality — behavior-preserving, not a
regression. See phase3-concepts.md for the function-by-function mapping to Phase 2.
"""

import argparse
from pathlib import Path

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings

load_dotenv()

CHROMA_PATH = Path(__file__).parent.parent.parent / ".chroma_langchain"
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_NAME = "lessons"
TOP_K = 3

PROMPT = ChatPromptTemplate.from_template("Context:\n{context}\n\nQuestion: {question}")

_vectorstore: Chroma | None = None


def get_vectorstore() -> Chroma:
    """Lazy-init so importing this module (e.g. in tests) has no side effects."""
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
            persist_directory=str(CHROMA_PATH),
        )
    return _vectorstore


def get_retriever(k: int = TOP_K):
    return get_vectorstore().as_retriever(search_kwargs={"k": k})


def format_context(docs) -> str:
    return "\n\n---\n\n".join(
        f"[Lesson {d.metadata['lesson_number']}, {d.metadata['filename']}]\n{d.page_content}"
        for d in docs
    )


def get_generation_chain():
    """Prompt -> Claude -> parsed text. Takes pre-formatted context + question."""
    llm = ChatAnthropic(model="claude-sonnet-4-5", max_tokens=1024)
    return PROMPT | llm | StrOutputParser()


def ask(question: str) -> tuple[str, list[dict]]:
    """Equivalent of Phase 2's retrieve() + ask() combined: retrieve once, reuse the
    same docs both to build the prompt context and to report citations."""
    docs = get_retriever().invoke(question)
    answer = get_generation_chain().invoke(
        {"context": format_context(docs), "question": question}
    )
    metadatas = [d.metadata for d in docs]
    return answer, metadatas


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3: LangChain-backed course Q&A CLI")
    parser.add_argument("question", help="Question to ask about the course")
    args = parser.parse_args()

    answer, cited = ask(args.question)
    print(answer)
    print("\nCited:")
    for m in cited:
        print(f"  - Lesson {m['lesson_number']}: {m['filename']}")
