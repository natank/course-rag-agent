from pathlib import Path

lesson_file = Path.home() / "Projects" / "LLM-CODING-COURSE" / "docs" / "lesson-1" / "lesson-1.md"

content = lesson_file.read_text()

print(f"Length: {len(content)} chars")
print(f"First 200 chars:\n{content[:200]}")
