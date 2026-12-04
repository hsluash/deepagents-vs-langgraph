from collections.abc import Iterator
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from agentbench.corpus import Company, write_corpus


class FakeToolModel(GenericFakeChatModel):
    """Scripted chat model that accepts bind_tools, so agents can be tested without an API."""

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ARG002
        return self


def scripted(*messages: AIMessage) -> FakeToolModel:
    return FakeToolModel(messages=iter(messages))


def looping_model(tool_call: dict) -> FakeToolModel:
    """A model that calls a tool forever (to test the step limit)."""

    def forever() -> Iterator[AIMessage]:
        i = 0
        while True:
            i += 1
            yield AIMessage(content="", tool_calls=[{**tool_call, "id": f"c{i}"}])

    return FakeToolModel(messages=forever())


@pytest.fixture(scope="session")
def corpus_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("corpus")
    write_corpus(path, seed=42, doc_words=400)
    return path


@pytest.fixture(scope="session")
def companies(corpus_dir) -> list[Company]:
    from agentbench.corpus import load_companies

    return load_companies(corpus_dir)
