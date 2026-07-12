from course_qa_agent import phase2_cli


class TestEmbedQuestion:
    def test_calls_openai_with_question_and_returns_vector(self, mocker):
        fake_response = mocker.Mock()
        fake_response.data = [mocker.Mock(embedding=[0.5, 0.6, 0.7])]
        fake_client = mocker.Mock()
        fake_client.embeddings.create.return_value = fake_response
        mocker.patch.object(phase2_cli, "get_openai_client", return_value=fake_client)

        vector = phase2_cli.embed_question("what does lesson 8 cover?")

        fake_client.embeddings.create.assert_called_once_with(
            model=phase2_cli.EMBEDDING_MODEL, input=["what does lesson 8 cover?"]
        )
        assert vector == [0.5, 0.6, 0.7]


class TestRetrieve:
    def test_queries_collection_with_embedded_question(self, mocker):
        mocker.patch.object(phase2_cli, "embed_question", return_value=[0.1, 0.2])
        fake_collection = mocker.Mock()
        fake_collection.query.return_value = {
            "documents": [["chunk one", "chunk two"]],
            "metadatas": [[{"lesson_number": 8, "filename": "lesson-8-plan.md"}, {"lesson_number": 40, "filename": "lesson-40-kickoff.md"}]],
        }
        mocker.patch.object(phase2_cli, "get_collection", return_value=fake_collection)

        chunks, metadatas = phase2_cli.retrieve("what does lesson 8 cover?")

        fake_collection.query.assert_called_once_with(
            query_embeddings=[[0.1, 0.2]], n_results=phase2_cli.TOP_K
        )
        assert chunks == ["chunk one", "chunk two"]
        assert metadatas[0]["lesson_number"] == 8

    def test_respects_custom_k(self, mocker):
        mocker.patch.object(phase2_cli, "embed_question", return_value=[0.1])
        fake_collection = mocker.Mock()
        fake_collection.query.return_value = {"documents": [[]], "metadatas": [[]]}
        mocker.patch.object(phase2_cli, "get_collection", return_value=fake_collection)

        phase2_cli.retrieve("a question", k=5)

        fake_collection.query.assert_called_once_with(query_embeddings=[[0.1]], n_results=5)


class TestAsk:
    def test_builds_context_from_retrieved_chunks_and_cites_metadata(self, mocker):
        metadatas = [{"lesson_number": 4, "filename": "lesson-4.md"}]
        mocker.patch.object(
            phase2_cli, "retrieve", return_value=(["regression test content"], metadatas)
        )
        fake_response = mocker.Mock()
        fake_response.content = [mocker.Mock(text="Lesson 4 introduces regression tests.")]
        fake_client = mocker.Mock()
        fake_client.messages.create.return_value = fake_response
        mocker.patch.object(phase2_cli, "get_anthropic_client", return_value=fake_client)

        answer, cited = phase2_cli.ask("Which lesson introduces regression tests?")

        assert answer == "Lesson 4 introduces regression tests."
        assert cited == metadatas
        sent_content = fake_client.messages.create.call_args.kwargs["messages"][0]["content"]
        assert "regression test content" in sent_content
        assert "[Lesson 4, lesson-4.md]" in sent_content

    def test_no_retrieved_chunks_still_calls_anthropic_with_empty_context(self, mocker):
        mocker.patch.object(phase2_cli, "retrieve", return_value=([], []))
        fake_response = mocker.Mock()
        fake_response.content = [mocker.Mock(text="I don't have enough context.")]
        fake_client = mocker.Mock()
        fake_client.messages.create.return_value = fake_response
        mocker.patch.object(phase2_cli, "get_anthropic_client", return_value=fake_client)

        answer, cited = phase2_cli.ask("an unanswerable question")

        assert answer == "I don't have enough context."
        assert cited == []
