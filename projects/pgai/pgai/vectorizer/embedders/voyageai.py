from collections.abc import AsyncGenerator, Callable
from typing import Any, Literal

from pydantic import BaseModel
from tokenizers import Tokenizer
from typing_extensions import override

from ..embeddings import (
    ApiKeyMixin,
    Embedder,
    EmbeddingResponse,
    EmbeddingVector,
    Usage,
    logger,
)

# Prefix identifying VoyageAI by MongoDB contextualized-embedding models
# (https://docs.voyageai.com/docs/contextualized-chunk-embeddings).
CONTEXTUALIZED_MODEL_PREFIX = "voyage-context-"


def voyage_max_tokens_per_batch(model: str) -> int:
    # According to https://docs.voyageai.com/docs/embeddings, the total number of
    # tokens in a single request is at most:
    # - 1M for voyage-4-lite, voyage-3.5-lite, and voyage-3-lite
    # - 320K for voyage-4, voyage-3.5, voyage-2, and voyage-3
    # - 120K for voyage-4-large, voyage-3-large, voyage-code-4, voyage-code-3,
    #   voyage-4-nano, voyage-finance-2, voyage-multilingual-2, voyage-law-2,
    #   the voyage-context-* models, and the older voyage-large-2* models.
    match model:
        case "voyage-4-lite" | "voyage-3.5-lite" | "voyage-3-lite":
            return 1_000_000
        case "voyage-4" | "voyage-3.5" | "voyage-2" | "voyage-3":
            return 320_000
        case _:
            return 120_000  # Conservative default for specialized and older models


def voyage_token_counter(
    model: str, api_key: str | None = None
) -> Callable[[str], int] | None:
    # Note: deferred import to avoid import overhead
    import voyageai

    client: voyageai.Client = voyageai.Client(api_key=api_key)
    try:
        tokenizer: Tokenizer = client.tokenizer(model)
        return lambda text: len(tokenizer.encode(text).tokens)
    except BaseException:
        logger.warn(f"Tokenizer for model '{model}' not found")
        return None


class VoyageAI(ApiKeyMixin, BaseModel, Embedder):
    """
    Embedder that uses VoyageAI by MongoDB to embed documents into vector
    representations.

    Both the plain text embedding models (e.g. ``voyage-3.5``, ``voyage-4``) and
    the contextualized-embedding models (``voyage-context-*``) are supported. A
    contextualized model is selected simply by passing a ``voyage-context-*``
    model name; the embedder then routes requests to the contextualized
    embeddings API. Each input string is embedded as its own independent
    document: on the document path the batch is sent using the nested
    ``list[list[str]]`` input format (each already-produced chunk wrapped as its
    own single-chunk document), so every input maps to exactly one embedding
    without relying on server-side auto-chunking. Queries are sent using the flat
    ``list[str]`` input format. Both input formats are supported per the official
    spec (https://docs.voyageai.com/docs/contextualized-chunk-embeddings).
    Cross-input contextualization is intentionally not used because generic
    ``embed``/``embed_many`` callers pass unrelated texts.

    Attributes:
        implementation (Literal["voyageai"]): The literal identifier for this
            implementation.
        model (str): The name of the VoyageAI by MongoDB model used for
            embeddings.
        input_type ("document" | "query" | None): Set the input type of the
            items to be embedded. If set, improves retrieval quality.
        output_dimension (int | None): Set the output dimension for embeddings.
            Supports 256, 512, 1024, or 2048 for newer models (voyage-3.x and
            voyage-4, including the voyage-context-* models).
            Lower dimensions reduce storage and improve search speed with slight
            accuracy trade-off (Matryoshka embeddings).
        output_dtype (str | None): Set the output data type for embeddings.
            Supports "float" (default), "int8", "uint8", "binary", "ubinary".
            Quantized types reduce network bandwidth and API costs. Embeddings
            are automatically converted to float for storage in PostgreSQL.

    """

    implementation: Literal["voyageai"]
    model: str
    input_type: Literal["document"] | Literal["query"] | None = None
    output_dimension: int | None = None
    output_dtype: str | None = None

    def _is_contextualized(self) -> bool:
        return self.model.startswith(CONTEXTUALIZED_MODEL_PREFIX)

    @override
    async def embed(
        self, documents: list[str]
    ) -> AsyncGenerator[list[EmbeddingVector], None]:
        """
        Embeds a list of documents into vectors using the VoyageAI embeddings API.

        Args:
            documents (list[str]): A list of documents to be embedded.

        Returns:
            Sequence[EmbeddingVector]: The embeddings for each document.
        """
        await logger.adebug(f"Chunks produced: {len(documents)}")
        token_counter = self._token_counter()
        chunk_lengths = (
            [0 for _ in documents]
            if token_counter is None
            else [token_counter(doc) for doc in documents]
        )
        async for embeddings in self.batch_chunks_and_embed(documents, chunk_lengths):
            yield embeddings

    @override
    def _max_chunks_per_batch(self) -> int:
        return 128

    @override
    def _max_tokens_per_batch(self) -> int | None:
        return voyage_max_tokens_per_batch(self.model)

    def _token_counter(self) -> Callable[[str], int] | None:
        return voyage_token_counter(self.model, self._api_key)

    @override
    async def call_embed_api(self, documents: list[str]) -> EmbeddingResponse:
        # Note: deferred import to avoid import overhead
        import voyageai

        client = voyageai.AsyncClient(api_key=self._api_key)
        if self._is_contextualized():
            return await self._call_contextualized_embed_api(client, documents)

        # Build API call parameters
        params: dict[str, Any] = {
            "model": self.model,
            "input_type": self.input_type,
        }
        if self.output_dimension is not None:
            params["output_dimension"] = self.output_dimension
        if self.output_dtype is not None:
            params["output_dtype"] = self.output_dtype

        response = await client.embed(
            documents,
            **params,
        )
        usage = Usage(
            prompt_tokens=response.total_tokens,
            total_tokens=response.total_tokens,
        )
        return EmbeddingResponse(embeddings=response.embeddings, usage=usage)

    async def _call_contextualized_embed_api(
        self, client: Any, documents: list[str]
    ) -> EmbeddingResponse:
        """
        Embed a batch using the contextualized embeddings API.

        The ``contextualized_embed`` ``inputs`` argument accepts both formats of
        the official spec (``Union[list[list[str]], list[str]]``):

        - Documents (``input_type`` "document" or unset) are sent as the nested
          ``list[list[str]]`` format. Each already-produced chunk is wrapped as
          its own single-chunk document (``[[chunk], ...]``), so the API returns
          exactly one embedding per input without relying on server-side
          auto-chunking splitting behaviour.
        - Queries (``input_type`` "query") are sent as the flat ``list[str]``
          format, one query per element, each yielding one embedding.

        See https://docs.voyageai.com/docs/contextualized-chunk-embeddings.
        """
        params: dict[str, Any] = {"model": self.model}
        if self.output_dimension is not None:
            params["output_dimension"] = self.output_dimension
        if self.output_dtype is not None:
            params["output_dtype"] = self.output_dtype
        if self.input_type is not None:
            params["input_type"] = self.input_type

        inputs: list[str] | list[list[str]]
        if self.input_type == "query":
            # Flat list[str]: one query per element.
            inputs = documents
        else:
            # Nested list[list[str]]: one single-chunk document per element.
            inputs = [[document] for document in documents]

        response = await client.contextualized_embed(inputs, **params)

        # Every input yields exactly one chunk, hence one embedding.
        embeddings = [result.embeddings[0] for result in response.results]
        usage = Usage(
            prompt_tokens=response.total_tokens,
            total_tokens=response.total_tokens,
        )
        return EmbeddingResponse(embeddings=embeddings, usage=usage)
