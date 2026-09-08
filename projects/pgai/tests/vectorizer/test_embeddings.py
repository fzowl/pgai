import os
from typing import Any

import pytest
from dotenv import load_dotenv

from pgai.vectorizer.embedders import OpenAI, VoyageAI
from pgai.vectorizer.embedders.voyageai import voyage_max_tokens_per_batch
from pgai.vectorizer.embeddings import (
    batch_indices,
)

token_documents = [5, 1, 1, 1, 1, 1, 1, 1, 1]
string_documents = [1, 8, 2, 5, 9, 5, 6, 11]


@pytest.mark.parametrize(
    "input,batch_size,token_limit,expected,error",
    [
        (
            [],
            1,
            None,
            [],
            None,
        ),
        (
            token_documents,
            1,
            None,
            [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9)],
            None,
        ),
        (
            token_documents,
            3,
            None,
            [(0, 3), (3, 6), (6, 9)],
            None,
        ),
        (
            token_documents,
            5,
            None,
            [(0, 5), (5, 9)],
            None,
        ),
        (
            token_documents,
            5,
            6,
            [(0, 2), (2, 7), (7, 9)],
            None,
        ),
        (
            token_documents,
            5,
            2,
            None,
            "chunk length 5 greater than max_tokens_per_batch 2",
        ),
        (
            string_documents,
            5,
            20,
            [(0, 4), (4, 7), (7, 8)],
            None,
        ),
    ],
)
def test_batch_indices(
    input: list[int],
    batch_size: int,
    token_limit: int | None,
    expected: list[tuple[int, int]],
    error: str,
):
    try:
        indices = batch_indices(input, batch_size, token_limit)
        assert indices == expected
    except BaseException as e:
        assert str(e) == error


@pytest.fixture
def openai_client() -> OpenAI:
    """Create an OpenAI client."""
    load_dotenv()
    client = OpenAI(
        implementation="openai",
        model="text-embedding-3-small",
        api_key_name="OPENAI_API_KEY",  # type: ignore
    )
    client.set_api_key({"OPENAI_API_KEY": os.getenv("OPENAI_API_KEY")})
    return client


async def test_openai_embeddings(openai_client: OpenAI):
    result = openai_client.embed(
        ["a"] * 800  # 800 chunks each 1 token
    )
    assert (
        len([value async for value in result][0]) == 800
    )  # One request with 800 embedding vectors


async def test_openai_embeddings_breaks_300k_tokens_but_fits_estimator(
    openai_client: OpenAI,
):
    result = openai_client.embed(
        ["ф" * 300] * 1001  # 1001 chunks each 300 token = 300300 tokens
    )
    # Estimator counts utf-8 bytes as 0.25 tokens
    # which in this case is just 150150 tokens so input goes through one request
    responses = [response async for response in result]
    assert len(responses) == 1
    assert len(responses[0]) == 1001  # One request with 1001 embedding vectors


async def test_openai_embeddings_breaks_300k_tokens_and_also_estimator(
    openai_client: OpenAI,
):
    result = openai_client.embed(
        ["中" * 1000] * 500  # 500 chunks each 1000 token = 500000 tokens
    )
    # Estimator counts utf-8 bytes as 0.25 tokens
    # zhong is 3 bytes = 0.75 tokens * 1000 * 500 = 375000 tokens
    # which should mean 2 requests
    responses = [response async for response in result]
    assert len(responses) == 2


async def test_openai_embeddings_doesnt_break_300k_tokens_but_estimator(
    openai_client: OpenAI,
):
    result = openai_client.embed(
        ["apple " * 1000] * 299  # 299 chunks each 1001 token = 299299 tokens
    )
    # Estimator counts utf-8 bytes as 0.25 tokens
    # "apple " is 6 bytes = 1.5 tokens * 1000 * 299 = 448500 tokens
    # which should mean 2 requests
    responses = [response async for response in result]
    assert len(responses) == 2


@pytest.mark.parametrize(
    "model,expected",
    [
        ("voyage-4-lite", 1_000_000),
        ("voyage-3.5-lite", 1_000_000),
        ("voyage-3-lite", 1_000_000),
        ("voyage-4", 320_000),
        ("voyage-3.5", 320_000),
        ("voyage-3", 320_000),
        ("voyage-2", 320_000),
        ("voyage-4-large", 120_000),
        ("voyage-code-4", 120_000),
        ("voyage-finance-2", 120_000),
        ("voyage-law-2", 120_000),
        ("voyage-context-3", 120_000),
        ("voyage-context-4", 120_000),
        # Unknown/future models fall back to the conservative default.
        ("some-new-model", 120_000),
    ],
)
def test_voyage_max_tokens_per_batch(model: str, expected: int):
    assert voyage_max_tokens_per_batch(model) == expected


class _FakeContextResult:
    def __init__(self, embedding: list[float]):
        # The API returns a list of chunk embeddings per input; here each input
        # resolves to exactly one chunk.
        self.embeddings = [embedding]


class _FakeContextResponse:
    def __init__(self, n: int):
        self.results = [_FakeContextResult([float(i)]) for i in range(n)]
        self.total_tokens = n


class _FakeAsyncClient:
    """Records the last contextualized_embed call for assertions."""

    last_call: dict[str, Any] = {}

    def __init__(self, api_key: str | None = None):
        pass

    async def contextualized_embed(self, inputs: Any, **kwargs: Any):
        _FakeAsyncClient.last_call = {"inputs": inputs, "kwargs": kwargs}
        return _FakeContextResponse(len(inputs))


def _make_voyageai(model: str, input_type: str | None) -> VoyageAI:
    embedder = VoyageAI(
        implementation="voyageai",
        model=model,
        input_type=input_type,  # type: ignore
        api_key_name="VOYAGE_API_KEY",  # type: ignore
    )
    embedder.set_api_key({"VOYAGE_API_KEY": "fake"})
    return embedder


async def test_voyageai_contextualized_document_path(monkeypatch: pytest.MonkeyPatch):
    import voyageai

    monkeypatch.setattr(voyageai, "AsyncClient", _FakeAsyncClient)
    embedder = _make_voyageai("voyage-context-4", "document")

    response = await embedder.call_embed_api(["a", "b", "c"])

    call = _FakeAsyncClient.last_call
    # Documents use the nested list[list[str]] format: each already-produced
    # chunk is wrapped as its own single-chunk document, so the API returns
    # exactly one embedding per input without server-side auto-chunking.
    assert call["inputs"] == [["a"], ["b"], ["c"]]
    assert call["kwargs"]["input_type"] == "document"
    # One embedding per input.
    assert len(response.embeddings) == 3


async def test_voyageai_contextualized_query_path(monkeypatch: pytest.MonkeyPatch):
    import voyageai

    monkeypatch.setattr(voyageai, "AsyncClient", _FakeAsyncClient)
    embedder = _make_voyageai("voyage-context-4", "query")

    response = await embedder.call_embed_api(["what is pgai?"])

    call = _FakeAsyncClient.last_call
    # Queries use the flat list[str] format, one query per element.
    assert call["inputs"] == ["what is pgai?"]
    assert call["kwargs"]["input_type"] == "query"
    assert len(response.embeddings) == 1


async def test_voyageai_contextualized_default_input_type(
    monkeypatch: pytest.MonkeyPatch,
):
    import voyageai

    monkeypatch.setattr(voyageai, "AsyncClient", _FakeAsyncClient)
    # input_type unset defaults to the nested (document) format.
    embedder = _make_voyageai("voyage-context-4", None)

    response = await embedder.call_embed_api(["a", "b"])

    call = _FakeAsyncClient.last_call
    assert call["inputs"] == [["a"], ["b"]]
    # No input_type is sent when it is unset.
    assert "input_type" not in call["kwargs"]
    assert len(response.embeddings) == 2
