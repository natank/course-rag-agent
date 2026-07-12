from course_qa_agent import phase1_cli


class TestAsk:
    def test_sends_hardcoded_context_and_question_to_anthropic(self, mocker):
        fake_response = mocker.Mock()
        fake_response.content = [mocker.Mock(text="the answer")]
        fake_client = mocker.Mock()
        fake_client.messages.create.return_value = fake_response
        mocker.patch.object(phase1_cli, "get_client", return_value=fake_client)

        result = phase1_cli.ask("What is this course about?")

        assert result == "the answer"
        call_kwargs = fake_client.messages.create.call_args.kwargs
        sent_content = call_kwargs["messages"][0]["content"]
        assert phase1_cli.CONTEXT in sent_content
        assert "What is this course about?" in sent_content

    def test_different_questions_produce_different_prompts(self, mocker):
        fake_response = mocker.Mock()
        fake_response.content = [mocker.Mock(text="answer")]
        fake_client = mocker.Mock()
        fake_client.messages.create.return_value = fake_response
        mocker.patch.object(phase1_cli, "get_client", return_value=fake_client)

        phase1_cli.ask("question one")
        phase1_cli.ask("question two")

        first_call, second_call = fake_client.messages.create.call_args_list
        first_content = first_call.kwargs["messages"][0]["content"]
        second_content = second_call.kwargs["messages"][0]["content"]
        assert "question one" in first_content
        assert "question two" in second_content
        assert first_content != second_content
