import tokenizers

class EmbeddingsObject:
    embeddings: list[list[float]]
    total_tokens: int

class ContextualizedEmbeddingsResult:
    embeddings: list[list[float]]
    index: int

class ContextualizedEmbeddingsObject:
    results: list[ContextualizedEmbeddingsResult]
    total_tokens: int

class Client:
    """Voyage AI Client

    Args:
        api_key (str): Your API key.
        max_retries (int): Maximum number of retries if API call fails.
        timeout (float): Timeout in seconds.
    """
    def __init__(
        self,
        api_key: str | None = ...,
        max_retries: int = ...,
        timeout: float | None = ...,
    ) -> None: ...
    def tokenizer(self, model: str) -> tokenizers.Tokenizer: ...

class AsyncClient:
    """Voyage AI Async Client

    Args:
        api_key (str): Your API key.
        max_retries (int): Maximum number of retries if API call fails.
        timeout (float): Timeout in seconds.
    """
    def __init__(
        self,
        api_key: str | None = ...,
        max_retries: int = ...,
        timeout: float | None = ...,
        base_url: str | None = ...,
    ) -> None: ...
    def append_client_metadata(self, name: str, version: str) -> None: ...
    async def embed(
        self,
        texts: list[str],
        model: str | None = ...,
        input_type: str | None = ...,
        truncation: bool = ...,
        output_dimension: int | None = ...,
        output_dtype: str | None = ...,
    ) -> EmbeddingsObject: ...
    async def contextualized_embed(
        self,
        inputs: list[str] | list[list[str]],
        model: str,
        input_type: str | None = ...,
        output_dtype: str | None = ...,
        output_dimension: int | None = ...,
        enable_auto_chunking: bool = ...,
        chunk_size: int | None = ...,
    ) -> ContextualizedEmbeddingsObject: ...
