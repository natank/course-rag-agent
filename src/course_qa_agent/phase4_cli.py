"""Phase 4: LangGraph agent that decides between retrieval and structured
tool calls, instead of always retrieving (Phases 2-3's fixed path).

Per phase4-concepts.md: the agent is the LLM-plus-decision-loop, not a
separate component. Each turn, the model sees the question and any tool
results so far, and decides whether to call another tool or answer.

Verification bar (03-task-plan.md 4.4): three question types must each
route to the correct tool/retriever without hardcoding which path to take.
"""

import argparse

from dotenv import load_dotenv
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

from course_qa_agent.phase3_cli import format_context, get_retriever
from course_qa_agent.tools import get_lesson_status, list_lessons

load_dotenv()

MODEL = "claude-sonnet-4-5"


@tool
def retrieve(question: str) -> str:
    """Search the lesson corpus for content relevant to a question and
    return the matching chunks with their lesson/file citations.

    Use this for content questions (e.g. "which lesson covers X?") — not for
    counting lessons or checking a lesson's status, which have exact
    structured answers via the other tools.
    """
    docs = get_retriever().invoke(question)
    if not docs:
        return "No relevant lesson content found."
    return format_context(docs)


def build_agent():
    return create_react_agent(
        model=MODEL,
        tools=[list_lessons, get_lesson_status, retrieve],
    )


def ask(question: str) -> str:
    agent = build_agent()
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 4: LangGraph agent course Q&A CLI")
    parser.add_argument("question", help="Question to ask about the course")
    args = parser.parse_args()

    print(ask(args.question))
