from pathlib import Path

from course_qa_agent import phase3_ingest


class TestLessonNumberFromPath:
    def test_simple_lesson_number(self):
        path = Path("/docs/lesson-8/lesson-8-plan.md")
        assert phase3_ingest.lesson_number_from_path(path) == 8

    def test_uses_parent_folder_not_filename(self):
        path = Path("/docs/lesson-20/product-vision.md")
        assert phase3_ingest.lesson_number_from_path(path) == 20


class TestLoadLessonDocuments:
    def test_one_document_per_file_with_lesson_metadata(self, tmp_path, mocker):
        lesson_dir = tmp_path / "lesson-8"
        lesson_dir.mkdir()
        (lesson_dir / "lesson-8-plan.md").write_text("Lesson 8 content.")

        mocker.patch.object(phase3_ingest, "LESSON_CORPUS", tmp_path)

        docs = phase3_ingest.load_lesson_documents()

        assert len(docs) == 1
        assert docs[0].page_content == "Lesson 8 content."
        assert docs[0].metadata == {"lesson_number": 8, "filename": "lesson-8-plan.md"}

    def test_empty_files_are_skipped(self, tmp_path, mocker):
        lesson_dir = tmp_path / "lesson-1"
        lesson_dir.mkdir()
        (lesson_dir / "empty.md").write_text("   \n  ")

        mocker.patch.object(phase3_ingest, "LESSON_CORPUS", tmp_path)

        docs = phase3_ingest.load_lesson_documents()

        assert docs == []

    def test_content_is_stripped(self, tmp_path, mocker):
        lesson_dir = tmp_path / "lesson-1"
        lesson_dir.mkdir()
        (lesson_dir / "lesson-1.md").write_text("  \n  content here  \n  ")

        mocker.patch.object(phase3_ingest, "LESSON_CORPUS", tmp_path)

        [doc] = phase3_ingest.load_lesson_documents()

        assert doc.page_content == "content here"


class TestBuildVectorstore:
    def test_calls_chroma_from_documents_with_embeddings_and_persist_path(self, mocker):
        fake_docs = [mocker.Mock()]
        fake_from_documents = mocker.patch.object(phase3_ingest.Chroma, "from_documents")
        fake_embeddings_cls = mocker.patch.object(phase3_ingest, "OpenAIEmbeddings")

        phase3_ingest.build_vectorstore(fake_docs)

        fake_embeddings_cls.assert_called_once_with(model=phase3_ingest.EMBEDDING_MODEL)
        fake_from_documents.assert_called_once_with(
            documents=fake_docs,
            embedding=fake_embeddings_cls.return_value,
            collection_name=phase3_ingest.COLLECTION_NAME,
            persist_directory=str(phase3_ingest.CHROMA_PATH),
        )
