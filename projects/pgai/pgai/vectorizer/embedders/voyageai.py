from collections.abc import AsyncGenerator, Callable
from typing import TYPE_CHECKING, Any, Literal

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

if TYPE_CHECKING:
    import voyageai

# Maximum number of inputs in a single request, for both the embeddings and the
# contextualized embeddings endpoints.
# See https://docs.voyageai.com/docs/embeddings
VOYAGE_MAX_INPUTS_PER_REQUEST = 1000

# The contextualized embedding models are selected by this model name prefix.
# See https://docs.voyageai.com/docs/contextualized-chunk-embeddings
CONTEXTUALIZED_MODEL_PREFIX = "voyage-context-"

# Largest chunk size accepted with `enable_auto_chunking`. Using it makes each
# input document come back as a single chunk, unless it is longer than this.
CONTEXTUALIZED_CHUNK_SIZE = 32_000

# Models that accept `output_dimension` (Matryoshka embeddings: 256, 512, 1024
# or 2048). All other models have a single, fixed output dimension.
# See https://docs.voyageai.com/docs/flexible-dimensions-and-quantization
MATRYOSHKA_MODELS = frozenset(
    {
        "voyage-4-large",
        "voyage-4",
        "voyage-4-lite",
        "voyage-code-4",
        "voyage-3-large",
        "voyage-3.5",
        "voyage-3.5-lite",
        "voyage-code-3",
        "voyage-context-4",
        "voyage-context-3",
    }
)

# Name under which pgai is registered in the `X-Voyage-Wrapper` header.
VOYAGE_WRAPPER_NAME = "pgai"


def voyage_max_tokens_per_batch(model: str) -> int | None:
    # According to https://docs.voyageai.com/docs/embeddings and
    # https://docs.voyageai.com/docs/contextualized-chunk-embeddings
    # The total number of tokens in the list is at most:
    # - 1M for voyage-4-lite, voyage-3.5-lite and voyage-3-lite
    # - 320K for voyage-4, voyage-3.5, voyage-3 and voyage-2
    # - 120K for voyage-4-large, voyage-3-large, voyage-code-3, voyage-finance-2,
    #   voyage-law-2, voyage-multilingual-2, voyage-large-2-instruct,
    #   voyage-large-2 and the voyage-context-* models (with auto-chunking)
    match model:
        case "voyage-4-lite" | "voyage-3.5-lite" | "voyage-3-lite":
            return 1_000_000
        case "voyage-4" | "voyage-3.5" | "voyage-3" | "voyage-2":
            return 320_000
        case (
            "voyage-4-large"
            | "voyage-3-large"
            | "voyage-code-3"
            | "voyage-finance-2"
            | "voyage-law-2"
            | "voyage-multilingual-2"
            | "voyage-large-2-instruct"
            | "voyage-large-2"
            | "voyage-context-4"
            | "voyage-context-3"
        ):
            return 120_000
        case "voyage-code-4":
            # No per-request token limit is documented for voyage-code-4, so
            # none is enforced: requests are only limited to 1000 inputs.
            return None
        case _:
            return 120_000  # Conservative default for other and older models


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


def _voyage_client(api_key: str) -> "voyageai.AsyncClient":
    # Note: deferred import to avoid import overhead
    import voyageai

    from pgai import __version__

    client = voyageai.AsyncClient(api_key=api_key)
    # Registers pgai in the X-Voyage-Wrapper header; the SDK sets the
    # User-Agent and X-Voyage-Model headers.
    client.append_client_metadata(VOYAGE_WRAPPER_NAME, __version__)
    return client


class VoyageAI(ApiKeyMixin, BaseModel, Embedder):
    """
    Embedder that uses Voyage AI by MongoDB to embed documents into vector
    representations.

    Plain text models (e.g. ``voyage-4``, ``voyage-3.5``) use the embeddings
    API. Models named ``voyage-context-*`` use the contextualized embeddings API:
    every input is a full document that Voyage chunks (``enable_auto_chunking``
    with ``chunk_size`` 32000) and embeds with its context. These models
    require ``input_type`` to be ``document`` or ``query``; queries are not
    chunked.

    Attributes:
        implementation (Literal["voyageai"]): The literal identifier for this
            implementation.
        model (str): The name of the Voyage AI model used for embeddings.
        dimensions (int | None): The number of dimensions of the vectors, as
            configured with ``ai.embedding_voyageai``. For models that support
            Matryoshka embeddings (voyage-4 family, voyage-code-4,
            voyage-3-large, voyage-3.5, voyage-3.5-lite, voyage-code-3 and the
            voyage-context-* models) it is sent as ``output_dimension``
            (256, 512, 1024 or 2048). Other models have a fixed dimension.
        input_type ("document" | "query" | None): Set the input type of the
            items to be embedded. If set, improves retrieval quality.
        output_dimension (int | None): Set the output dimension for embeddings,
            overriding ``dimensions``. Supports 256, 512, 1024, or 2048 for
            Matryoshka models. Lower dimensions reduce storage and improve
            search speed with slight accuracy trade-off.
        output_dtype (str | None): Set the output data type for embeddings.
            Supports "float" (default), "int8", "uint8", "binary", "ubinary".
            Quantized types reduce network bandwidth and API costs. Embeddings
            are automatically converted to float for storage in PostgreSQL.

    """

    implementation: Literal["voyageai"]
    model: str
    dimensions: int | None = None
    input_type: Literal["document"] | Literal["query"] | None = None
    output_dimension: int | None = None
    output_dtype: str | None = None

    @override
    async def embed(
        self, documents: list[str]
    ) -> AsyncGenerator[list[EmbeddingVector], None]:
        """
        Embeds a list of documents into vectors using the Voyage AI embeddings API.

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
        return VOYAGE_MAX_INPUTS_PER_REQUEST

    @override
    def _max_tokens_per_batch(self) -> int | None:
        return voyage_max_tokens_per_batch(self.model)

    def _token_counter(self) -> Callable[[str], int] | None:
        return voyage_token_counter(self.model, self._api_key)

    def _is_contextualized(self) -> bool:
        return self.model.startswith(CONTEXTUALIZED_MODEL_PREFIX)

    def _output_dimension(self) -> int | None:
        if self.output_dimension is not None:
            return self.output_dimension
        if self.dimensions is not None and self.model in MATRYOSHKA_MODELS:
            return self.dimensions
        return None

    def _embed_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"model": self.model}
        if self.input_type is not None:
            params["input_type"] = self.input_type
        output_dimension = self._output_dimension()
        if output_dimension is not None:
            params["output_dimension"] = output_dimension
        if self.output_dtype is not None:
            params["output_dtype"] = self.output_dtype
        return params

    @override
    async def call_embed_api(self, documents: list[str]) -> EmbeddingResponse:
        client = _voyage_client(self._api_key)
        if self._is_contextualized():
            return await self._call_contextualized_embed_api(client, documents)

        response = await client.embed(documents, **self._embed_params())
        usage = Usage(
            prompt_tokens=response.total_tokens,
            total_tokens=response.total_tokens,
        )
        return EmbeddingResponse(embeddings=response.embeddings, usage=usage)

    async def _call_contextualized_embed_api(
        self, client: "voyageai.AsyncClient", documents: list[str]
    ) -> EmbeddingResponse:
        """
        Embeds the documents with a voyage-context-* model.

        Documents (``input_type`` "document") are sent as a flat ``list[str]``
        with auto-chunking on: one string is one document, and the API rejects
        nested lists in this mode. Queries (``input_type`` "query") are sent
        without auto-chunking, since the API rejects it for queries.
        """
        if self.input_type is None:
            raise ValueError(
                f"model '{self.model}' requires input_type to be 'document' or "
                "'query'"
            )
        params = self._embed_params()
        if self.input_type == "document":
            params["enable_auto_chunking"] = True
            params["chunk_size"] = CONTEXTUALIZED_CHUNK_SIZE

        response = await client.contextualized_embed(documents, **params)

        if len(response.results) != len(documents):
            raise ValueError(
                f"expected {len(documents)} results from '{self.model}', "
                f"got {len(response.results)}"
            )
        embeddings: list[list[float]] = []
        for index, result in enumerate(response.results):
            # More than one embedding means the document was longer than the
            # chunk size and has been split, so it has no single embedding.
            if len(result.embeddings) != 1:
                raise ValueError(
                    f"document {index} was split into {len(result.embeddings)} "
                    f"chunks by '{self.model}', expected exactly 1"
                )
            embeddings.append(result.embeddings[0])
        usage = Usage(
            prompt_tokens=response.total_tokens,
            total_tokens=response.total_tokens,
        )
        return EmbeddingResponse(embeddings=embeddings, usage=usage)
