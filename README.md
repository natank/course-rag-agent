# course-rag-agent

A RAG + tool-use agent that answers questions about a course's lesson corpus, citing
sources — built in layered phases (raw SDK → RAG → LangChain → LangGraph → eval) as a
hands-on Python/AI-engineering learning project.

Given a question like *"which lesson introduces regression tests?"*, the agent
retrieves the relevant lesson content from a local vector store, answers grounded in
that content, and cites exactly which lesson file it used — instead of guessing.

## Why this exists

Built as a demo project for transitioning from full-stack (React/Node) into AI
engineering — a deliberate, documented path from raw LLM API calls up through a real
retrieval pipeline and (in later phases) a tool-using agent. Full requirements → design
→ task-plan trail lives in the sibling
[`ai-career-path`](../ai-career-path) repo.

## How it's built — phase by phase

| Phase | What it adds | Key file |
|---|---|---|
| 0 | Python/`uv` environment | `src/course_qa_agent/scratch.py` |
| 1 | Raw Anthropic SDK call, hardcoded context | `src/course_qa_agent/phase1_cli.py` |
| 2 | Real RAG: chunk → embed → store → retrieve | `src/course_qa_agent/ingest.py`, `phase2_cli.py` |
| 3 | Rebuilt on LangChain primitives | `src/course_qa_agent/phase3_ingest.py`, `phase3_cli.py` |
| 4 | LangGraph agent loop + tool use | *(planned)* |
| 5 | Lightweight evaluation pass | *(planned)* |

Each phase is a runnable, demoable increment — not a throwaway step toward the "real"
version at the end.

## Phase 2 in one picture

```
Ingestion (one-time)   docs/lesson-*/*.md → chunk (1/file) → embed (OpenAI) → Chroma

Query (per question)   question → embed → nearest chunks (Chroma) → prompt → Claude → answer + citation
```

Embeddings use OpenAI (`text-embedding-3-small`); generation uses Anthropic (Claude) —
a deliberate multi-provider split, not a workaround.

Phase 3 is the same picture, rebuilt on LangChain primitives (`DirectoryLoader`,
`Chroma`, an LCEL chain) instead of hand-rolled OpenAI/Chroma calls — same chunking
decision, same embedding model, same behavior. LangChain doesn't replace OpenAI or
Chroma, it standardizes the interface to them (see `ai-career-path/phase3-concepts.md`
for the full breakdown).

## Running it

```bash
uv sync

# Phase 2 (hand-rolled)
uv run src/course_qa_agent/ingest.py                       # one-time: build the vector store
uv run src/course_qa_agent/phase2_cli.py "your question"   # ask a question

# Phase 3 (LangChain), functionally equivalent
uv run src/course_qa_agent/phase3_ingest.py
uv run src/course_qa_agent/phase3_cli.py "your question"
```

Requires `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in a local `.env` (gitignored).

## Tests

```bash
uv run pytest
```

Unit tests cover the pure logic (file discovery, chunking, lesson-number parsing,
prompt/context construction) plus the OpenAI/Anthropic-calling functions with mocked
clients — no real API calls, no cost, runs in ~1s. See `tests/`.

## uv ↔ npm cheat sheet

For anyone coming from Node, like I was:

| npm | uv | notes |
|---|---|---|
| `package.json` | `pyproject.toml` | dependency + project manifest |
| `package-lock.json` | `uv.lock` | exact resolved versions |
| `node_modules/` | `.venv/` | installed deps live here, gitignored |
| `npm install` | `uv sync` | installs from lockfile |
| `npm install <pkg>` | `uv add <pkg>` | adds + installs a dependency |
| `npm run <script>` / `node file.js` | `uv run <file>.py` | runs inside the project's venv, no manual `source venv/bin/activate` needed |
| `npx <tool>` | `uvx <tool>` | run a tool without adding it as a project dep |
