from course_qa_agent import phase4_cli


def make_doc(mocker, lesson_number, filename, content):
    doc = mocker.Mock()
    doc.page_content = content
    doc.metadata = {"lesson_number": lesson_number, "filename": filename}
    return doc


class TestRetrieveTool:
    def test_returns_formatted_context_for_matching_docs(self, mocker):
        docs = [make_doc(mocker, 4, "lesson-4.md", "regression test content")]
        fake_retriever = mocker.Mock()
        fake_retriever.invoke.return_value = docs
        mocker.patch.object(phase4_cli, "get_retriever", return_value=fake_retriever)

        result = phase4_cli.retrieve.invoke({"question": "regression tests?"})

        assert "[Lesson 4, lesson-4.md]" in result
        assert "regression test content" in result

    def test_no_matches_returns_explicit_message(self, mocker):
        fake_retriever = mocker.Mock()
        fake_retriever.invoke.return_value = []
        mocker.patch.object(phase4_cli, "get_retriever", return_value=fake_retriever)

        result = phase4_cli.retrieve.invoke({"question": "an unanswerable question"})

        assert result == "No relevant lesson content found."


class TestAsk:
    def test_returns_final_agent_message_content(self, mocker):
        fake_agent = mocker.Mock()
        fake_message = mocker.Mock(content="Lesson 4 introduces regression tests.")
        fake_agent.invoke.return_value = {"messages": [mocker.Mock(), fake_message]}
        mocker.patch.object(phase4_cli, "build_agent", return_value=fake_agent)

        answer = phase4_cli.ask("Which lesson introduces regression tests?")

        assert answer == "Lesson 4 introduces regression tests."
        call_input = fake_agent.invoke.call_args.args[0]
        assert call_input["messages"][0]["content"] == (
            "Which lesson introduces regression tests?"
        )
