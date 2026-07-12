import argparse

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

# Hardcoded context for Phase 1 — no retrieval yet, that's Phase 2.
CONTEXT = """
for lesson 1 we developed:

Referenced documents:
1. lesson 1 voice over chunks: `lesson 1/lesson-1-video/public/chunks`
2. lesson 1 script voiceover ready: `lesson 1/script-inworld-ready.md`
"""

_client: Anthropic | None = None


def get_client() -> Anthropic:
    """Lazy-init so importing this module (e.g. in tests) has no side effects."""
    global _client
    if _client is None:
        _client = Anthropic()
    return _client


def ask(question: str) -> str:
    response = get_client().messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{CONTEXT}\n\nQuestion: {question}",
            }
        ],
    )
    return response.content[0].text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 1: raw Anthropic SDK CLI")
    parser.add_argument("question", help="Question to ask about the course")
    args = parser.parse_args()

    print(ask(args.question))
