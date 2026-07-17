from pathlib import Path

from course_qa_agent import tools


class TestLessonNumber:
    def test_parses_lesson_number_from_folder_name(self):
        assert tools._lesson_number(Path("/docs/lesson-8")) == 8

    def test_non_lesson_folder_returns_none(self):
        assert tools._lesson_number(Path("/docs/not-a-lesson")) is None


class TestListLessons:
    def test_returns_sorted_lesson_numbers(self, tmp_path, monkeypatch):
        for n in (8, 1, 20):
            (tmp_path / f"lesson-{n}").mkdir()
        (tmp_path / "not-a-lesson").mkdir()
        monkeypatch.setattr(tools, "LESSON_CORPUS", tmp_path)

        result = tools.list_lessons.invoke({})

        assert result == [1, 8, 20]


class TestGetLessonStatus:
    def test_reports_retrospective_present(self, tmp_path, monkeypatch):
        lesson_dir = tmp_path / "lesson-4"
        lesson_dir.mkdir()
        (lesson_dir / "retrospective.md").write_text("done")
        monkeypatch.setattr(tools, "LESSON_CORPUS", tmp_path)

        result = tools.get_lesson_status.invoke({"lesson_number": 4})

        assert result == {"lesson_number": 4, "has_retrospective": True}

    def test_reports_retrospective_missing(self, tmp_path, monkeypatch):
        (tmp_path / "lesson-20").mkdir()
        monkeypatch.setattr(tools, "LESSON_CORPUS", tmp_path)

        result = tools.get_lesson_status.invoke({"lesson_number": 20})

        assert result == {"lesson_number": 20, "has_retrospective": False}

    def test_unknown_lesson_returns_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(tools, "LESSON_CORPUS", tmp_path)

        result = tools.get_lesson_status.invoke({"lesson_number": 999})

        assert result == {"lesson_number": 999, "error": "lesson not found"}
