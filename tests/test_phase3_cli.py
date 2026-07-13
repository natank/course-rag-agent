from course_qa_agent import phase3_cli


def make_doc(mocker, lesson_number, filename, content):
    doc = mocker.Mock()
    doc.page_content = content
    doc.metadata = {"lesson_number": lesson_number, "filename": filename}
    return doc


class TestFormatContext:
    def test_formats_docs_with_lesson_and_filename_headers(self, mocker):
        docs = [make_doc(mocker, 4, "lesson-4.md", "regression test content")]

        context = phase3_cli.format_context(docs)

        assert "[Lesson 4, lesson-4.md]" in context
        assert "regression test content" in context

    def test_joins_multiple_docs_with_separator(self, mocker):
        docs = [
            make_doc(mocker, 8, "lesson-8-plan.md", "first"),
            make_doc(mocker, 40, "lesson-40-kickoff.md", "second"),
        ]

        context = phase3_cli.format_context(docs)

        assert "first" in context and "second" in context
        assert "---" in context


class TestGetRetriever:
    def test_builds_retriever_with_top_k(self, mocker):
        fake_vectorstore = mocker.Mock()
        mocker.patch.object(phase3_cli, "get_vectorstore", return_value=fake_vectorstore)

        phase3_cli.get_retriever(k=5)

        fake_vectorstore.as_retriever.assert_called_once_with(search_kwargs={"k": 5})

    def test_defaults_to_top_k_constant(self, mocker):
        fake_vectorstore = mocker.Mock()
        mocker.patch.object(phase3_cli, "get_vectorstore", return_value=fake_vectorstore)

        phase3_cli.get_retriever()

        fake_vectorstore.as_retriever.assert_called_once_with(
            search_kwargs={"k": phase3_cli.TOP_K}
        )


class TestAsk:
    def test_retrieves_once_and_reuses_docs_for_context_and_citations(self, mocker):
        docs = [make_doc(mocker, 4, "lesson-4.md", "regression test content")]
        fake_retriever = mocker.Mock()
        fake_retriever.invoke.return_value = docs
        mocker.patch.object(phase3_cli, "get_retriever", return_value=fake_retriever)

        fake_chain = mocker.Mock()
        fake_chain.invoke.return_value = "Lesson 4 introduces regression tests."
        mocker.patch.object(phase3_cli, "get_generation_chain", return_value=fake_chain)

        answer, cited = phase3_cli.ask("Which lesson introduces regression tests?")

        assert answer == "Lesson 4 introduces regression tests."
        assert cited == [{"lesson_number": 4, "filename": "lesson-4.md"}]
        fake_retriever.invoke.assert_called_once_with(
            "Which lesson introduces regression tests?"
        )
        chain_input = fake_chain.invoke.call_args.args[0]
        assert "regression test content" in chain_input["context"]
        assert chain_input["question"] == "Which lesson introduces regression tests?"

    def test_no_retrieved_docs_still_calls_chain_with_empty_context(self, mocker):
        fake_retriever = mocker.Mock()
        fake_retriever.invoke.return_value = []
        mocker.patch.object(phase3_cli, "get_retriever", return_value=fake_retriever)

        fake_chain = mocker.Mock()
        fake_chain.invoke.return_value = "I don't have enough context."
        mocker.patch.object(phase3_cli, "get_generation_chain", return_value=fake_chain)

        answer, cited = phase3_cli.ask("an unanswerable question")

        assert answer == "I don't have enough context."
        assert cited == []
