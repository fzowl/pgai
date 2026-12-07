from collections.abc import Callable
from typing import Any

import pytest
from aiohttp import web

from pgai import __version__
from pgai.vectorizer.embedders import LiteLLM, VoyageAI
from pgai.vectorizer.embedders import voyageai as voyageai_module
from pgai.vectorizer.embedders.voyageai import (
    VOYAGE_MAX_INPUTS_PER_REQUEST,
    voyage_max_tokens_per_batch,
)
from pgai.vectorizer.embeddings import (
    BatchingError,
    EmbeddingResponse,
    Usage,
    batch_indices,
)


def make_embedder(model: str, **kwargs: Any) -> VoyageAI:
    embedder = VoyageAI.model_validate(
        {
            "implementation": "voyageai",
            "model": model,
            "api_key_name": "VOYAGE_API_KEY",
            **kwargs,
        }
    )
    embedder.set_api_key({"VOYAGE_API_KEY": "pa-test"})
    return embedder


@pytest.mark.parametrize(
    "model,expected",
    [
        ("voyage-4-lite", 1_000_000),
        ("voyage-4", 320_000),
        ("voyage-4-large", 120_000),
        ("voyage-context-4", 120_000),
        ("voyage-code-4", None),
    ],
)
def test_voyage_max_tokens_per_batch(model: str, expected: int | None):
    assert voyage_max_tokens_per_batch(model) == expected


def test_batches_respect_token_and_input_limits():
    # 1M-token models are bound by the 1000 inputs limit...
    lite = batch_indices(
        [10] * 2500,
        max_chunks_per_batch=VOYAGE_MAX_INPUTS_PER_REQUEST,
        max_tokens_per_batch=voyage_max_tokens_per_batch("voyage-4-lite"),
    )
    assert lite == [(0, 1000), (1000, 2000), (2000, 2500)]
    # ...and 120K-token models by the token limit.
    large = batch_indices(
        [50_000] * 5,
        max_chunks_per_batch=VOYAGE_MAX_INPUTS_PER_REQUEST,
        max_tokens_per_batch=voyage_max_tokens_per_batch("voyage-4-large"),
    )
    assert large == [(0, 2), (2, 4), (4, 5)]
    with pytest.raises(BatchingError):
        batch_indices(
            [120_001],
            max_chunks_per_batch=VOYAGE_MAX_INPUTS_PER_REQUEST,
            max_tokens_per_batch=voyage_max_tokens_per_batch("voyage-4-large"),
        )


async def test_embed_keeps_input_order_across_batches(monkeypatch: pytest.MonkeyPatch):
    embedder = make_embedder("voyage-4-lite")

    # A document's "token count" is its numeric value: 600_000 tokens fills
    # most of a 1M token request, so the documents split into 3 requests.
    def token_counter(_self: VoyageAI) -> Callable[[str], int]:
        return int

    monkeypatch.setattr(VoyageAI, "_token_counter", token_counter)
    calls: list[list[str]] = []

    async def fake_call(_self: VoyageAI, documents: list[str]) -> EmbeddingResponse:
        calls.append(documents)
        return EmbeddingResponse(
            embeddings=[[float(d)] for d in documents], usage=Usage(0, 0)
        )

    monkeypatch.setattr(VoyageAI, "call_embed_api", fake_call)
    documents = ["600000", "600000", "100", "200", "900000"]
    vectors = [v async for batch in embedder.embed(documents) for v in batch]
    assert calls == [
        ["600000"],
        ["600000", "100", "200"],
        ["900000"],
    ]
    assert vectors == [[float(d)] for d in documents]


class FakeClient:
    """Records the contextualized_embed / embed calls"""

    def __init__(self, embeddings_per_result: int = 1):
        self.embeddings_per_result = embeddings_per_result
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    async def contextualized_embed(self, inputs: Any, **kwargs: Any) -> Any:
        self.calls.append((inputs, kwargs))
        results = [
            type(
                "R",
                (),
                {"embeddings": [[1.0, 2.0]] * self.embeddings_per_result},
            )()
            for _ in inputs
        ]
        return type("O", (), {"results": results, "total_tokens": 3})()

    async def embed(self, inputs: Any, **kwargs: Any) -> Any:
        self.calls.append((inputs, kwargs))
        return type(
            "O", (), {"embeddings": [[1.0, 2.0]] * len(inputs), "total_tokens": 3}
        )()


def use_client(monkeypatch: pytest.MonkeyPatch, client: FakeClient) -> None:
    def voyage_client(_api_key: str) -> FakeClient:
        return client

    monkeypatch.setattr(voyageai_module, "_voyage_client", voyage_client)


@pytest.fixture
def fake_client(monkeypatch: pytest.MonkeyPatch) -> FakeClient:
    client = FakeClient()
    use_client(monkeypatch, client)
    return client


async def test_contextualized_documents_are_flat_and_auto_chunked(
    fake_client: FakeClient,
):
    embedder = make_embedder("voyage-context-4", input_type="document")
    response = await embedder.call_embed_api(["a", "b"])
    assert len(response.embeddings) == 2
    inputs, kwargs = fake_client.calls[0]
    assert inputs == ["a", "b"]
    assert kwargs == {
        "model": "voyage-context-4",
        "input_type": "document",
        "enable_auto_chunking": True,
        "chunk_size": 32_000,
    }


async def test_contextualized_queries_are_not_auto_chunked(fake_client: FakeClient):
    embedder = make_embedder("voyage-context-4", input_type="query")
    await embedder.call_embed_api(["a", "b"])
    inputs, kwargs = fake_client.calls[0]
    assert inputs == ["a", "b"]
    assert kwargs == {"model": "voyage-context-4", "input_type": "query"}


async def test_contextualized_requires_input_type(fake_client: FakeClient):
    embedder = make_embedder("voyage-context-4")
    with pytest.raises(ValueError, match="requires input_type"):
        await embedder.call_embed_api(["a"])
    assert fake_client.calls == []


async def test_contextualized_rejects_a_document_split_into_chunks(
    monkeypatch: pytest.MonkeyPatch,
):
    client = FakeClient(embeddings_per_result=2)
    use_client(monkeypatch, client)
    embedder = make_embedder("voyage-context-4", input_type="document")
    with pytest.raises(ValueError, match="split into 2 chunks"):
        await embedder.call_embed_api(["a"])


@pytest.mark.parametrize(
    "model,expected",
    [
        ("voyage-4-lite", {"output_dimension": 512}),
        ("voyage-context-4", {"output_dimension": 512}),
        ("voyage-3-lite", {}),
        ("voyage-finance-2", {}),
    ],
)
async def test_dimensions_are_sent_only_to_matryoshka_models(
    fake_client: FakeClient, model: str, expected: dict[str, int]
):
    embedder = make_embedder(model, dimensions=512, input_type="document")
    await embedder.call_embed_api(["a"])
    _, kwargs = fake_client.calls[0]
    assert {k: v for k, v in kwargs.items() if k == "output_dimension"} == expected


async def test_request_headers(monkeypatch: pytest.MonkeyPatch, unused_tcp_port: int):
    """The SDK sets User-Agent and X-Voyage-Model; pgai adds X-Voyage-Wrapper"""
    import voyageai

    seen: list[dict[str, str]] = []

    async def handler(request: web.Request) -> web.Response:
        seen.append(dict(request.headers))
        body = await request.json()
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"object": "embedding", "embedding": [0.1, 0.2], "index": i}
                    for i, _ in enumerate(body["input"])
                ],
                "model": body["model"],
                "usage": {"total_tokens": 1},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/embeddings", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()

    real_client = voyageai.AsyncClient

    def local_client(api_key: str) -> voyageai.AsyncClient:
        return real_client(
            api_key=api_key, base_url=f"http://127.0.0.1:{unused_tcp_port}/v1"
        )

    monkeypatch.setattr(voyageai, "AsyncClient", local_client)
    try:
        embedder = make_embedder("voyage-4-lite", input_type="document")
        await embedder.call_embed_api(["hello"])
    finally:
        await runner.cleanup()

    assert len(seen) == 1
    headers = seen[0]
    assert headers["X-Voyage-Model"] == "voyage-4-lite"
    assert headers["X-Voyage-Wrapper"] == f"pgai/{__version__}"
    assert headers["User-Agent"].startswith("voyageai-python/")


async def test_litellm_voyage_request_headers(unused_tcp_port: int):
    """LiteLLM does not use the Voyage SDK, so pgai sets the Voyage headers"""
    seen: list[dict[str, str]] = []

    async def handler(request: web.Request) -> web.Response:
        seen.append(dict(request.headers))
        body = await request.json()
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {"object": "embedding", "embedding": [0.1, 0.2], "index": i}
                    for i, _ in enumerate(body["input"])
                ],
                "model": body["model"],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/embeddings", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
    try:
        embedder = LiteLLM.model_validate(
            {
                "implementation": "litellm",
                "model": "voyage/voyage-4-lite",
                "api_key_name": "VOYAGE_API_KEY",
                "extra_options": {"api_base": f"http://127.0.0.1:{unused_tcp_port}/v1"},
            }
        )
        embedder.set_api_key({"VOYAGE_API_KEY": "pa-test"})
        response = await embedder.call_embed_api(["hello"])
    finally:
        await runner.cleanup()

    assert response.embeddings == [[0.1, 0.2]]
    assert len(seen) == 1
    headers = {name.lower(): value for name, value in seen[0].items()}
    assert headers["x-voyage-model"] == "voyage-4-lite"
    assert headers["x-voyage-wrapper"] == f"pgai/{__version__}"
    assert headers["user-agent"].startswith("litellm/")
