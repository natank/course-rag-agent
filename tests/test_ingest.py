from pathlib import Path

import pytest

from course_qa_agent import ingest


class TestLessonNumberFromPath:
    def test_simple_lesson_number(self):
        path = Path("/docs/lesson-8/lesson-8-plan.md")
        assert ingest.lesson_number_from_path(path) == 8

    def test_two_digit_lesson_number(self):
        path = Path("/docs/lesson-37/lesson-37-kickoff.md")
        assert ingest.lesson_number_from_path(path) == 37

    def test_uses_parent_folder_not_filename(self):
        # Filename doesn't follow the lesson-N.md convention at all —
        # the lesson number must come from the folder, not the filename.
        path = Path("/docs/lesson-20/product-vision.md")
        assert ingest.lesson_number_from_path(path) == 20

    def test_non_lesson_folder_raises(self):
        path = Path("/docs/not-a-lesson/notes.md")
        with pytest.raises(AttributeError):
            ingest.lesson_number_from_path(path)


class TestChunkFiles:
    def test_one_chunk_per_file(self, tmp_path: Path):
        lesson_dir = tmp_path / "lesson-1"
        lesson_dir.mkdir()
        file_a = lesson_dir / "lesson-1.md"
        file_a.write_text("Lesson 1 content.")
        file_b = lesson_dir / "retrospective.md"
        file_b.write_text("Retro notes.")

        chunks = ingest.chunk_files([file_a, file_b])

        assert len(chunks) == 2
        assert {c["text"] for c in chunks} == {"Lesson 1 content.", "Retro notes."}

    def test_chunk_carries_lesson_metadata(self, tmp_path: Path):
        lesson_dir = tmp_path / "lesson-8"
        lesson_dir.mkdir()
        file = lesson_dir / "lesson-8-plan.md"
        file.write_text("Some content.")

        [chunk] = ingest.chunk_files([file])

        assert chunk["metadata"] == {"lesson_number": 8, "filename": "lesson-8-plan.md"}

    def test_empty_files_are_skipped(self, tmp_path: Path):
        lesson_dir = tmp_path / "lesson-1"
        lesson_dir.mkdir()
        empty_file = lesson_dir / "empty.md"
        empty_file.write_text("   \n  ")  # whitespace-only

        chunks = ingest.chunk_files([empty_file])

        assert chunks == []

    def test_chunk_text_is_stripped(self, tmp_path: Path):
        lesson_dir = tmp_path / "lesson-1"
        lesson_dir.mkdir()
        file = lesson_dir / "lesson-1.md"
        file.write_text("  \n  content here  \n  ")

        [chunk] = ingest.chunk_files([file])

        assert chunk["text"] == "content here"


class TestFindLessonFiles:
    def test_walks_lesson_folders_regardless_of_filename(self, tmp_path, monkeypatch):
        (tmp_path / "lesson-1").mkdir()
        (tmp_path / "lesson-1" / "lesson-1.md").write_text("a")
        (tmp_path / "lesson-1" / "retrospective.md").write_text("b")
        (tmp_path / "lesson-20").mkdir()
        (tmp_path / "lesson-20" / "product-vision.md").write_text("c")
        # A non-.md file and a non-lesson folder should both be ignored.
        (tmp_path / "lesson-1" / "screen-recording.mov").write_text("ignore me")
        (tmp_path / "not-a-lesson").mkdir()
        (tmp_path / "not-a-lesson" / "notes.md").write_text("ignore me too")

        monkeypatch.setattr(ingest, "LESSON_CORPUS", tmp_path)

        files = ingest.find_lesson_files()

        assert {f.name for f in files} == {"lesson-1.md", "retrospective.md", "product-vision.md"}


class TestEmbedChunks:
    def test_calls_openai_with_chunk_texts_and_returns_vectors(self, mocker):
        chunks = [{"text": "first"}, {"text": "second"}]
        fake_response = mocker.Mock()
        fake_response.data = [mocker.Mock(embedding=[0.1, 0.2]), mocker.Mock(embedding=[0.3, 0.4])]
        fake_client = mocker.Mock()
        fake_client.embeddings.create.return_value = fake_response
        mocker.patch.object(ingest, "get_client", return_value=fake_client)

        vectors = ingest.embed_chunks(chunks)

        fake_client.embeddings.create.assert_called_once_with(
            model=ingest.EMBEDDING_MODEL, input=["first", "second"]
        )
        assert vectors == [[0.1, 0.2], [0.3, 0.4]]
