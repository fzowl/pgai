# Use pgai with Voyage AI by MongoDB

This page shows you how to:

- [Configure pgai for Voyage AI by MongoDB](#configure-pgai-for-voyage-ai-by-mongodb)
- [Add AI functionality to your database](#usage)

## Configure pgai for Voyage AI by MongoDB

To use the Voyage AI by MongoDB functions, you need a [Voyage AI API key](https://docs.voyageai.com/docs/api-key-and-installation#authentication-with-api-keys).

In production, we suggest setting the API key using an environment variable.
During testing and development, it may be easiest to configure the key value
as a [session level parameter]. For more options and details, consult the
[Handling API keys](/projects/extension/docs/security/handling-api-keys.md) document.

[session level parameter]: https://www.postgresql.org/docs/current/config-setting.html#CONFIG-SETTING-SHELL

1. Set your Voyage key as an environment variable in your shell:
    ```bash
    export VOYAGE_API_KEY="this-is-my-super-secret-api-key-dont-tell"
    ```
1. Use the session level parameter when you connect to your database:

    ```bash
    PGOPTIONS="-c ai.voyage_api_key=$VOYAGE_API_KEY" psql -d "postgres://<username>:<password>@<host>:<port>/<database-name>"
    ```

1. Run your AI query:

   `ai.voyage_api_key` is set for the duration of your psql session, you do not need to specify it for pgai functions.

    ```sql
    SELECT * FROM ai.voyageai_embed('voyage-4-lite', 'sample text to embed');
    ```

## Usage

This section shows you how to use AI directly from your database using SQL.

- [Embed](#embed): generate [embeddings](https://docs.voyageai.com/docs/embeddings) using a
  specified model.
- [Rerank](#rerank): reorder documents by their relevance to a query using a
  [reranker](https://docs.voyageai.com/docs/reranker).

### Embed

Generate [embeddings](https://docs.voyageai.com/docs/embeddings) using a specified model.

- Request an embedding using a specific model:

    ```sql
    SELECT ai.voyageai_embed
    ( 'voyage-4-lite'
    , 'the purple elephant sits on a red mushroom'
    );
    ```

  The data returned looks like:

    ```text
                          voyageai_embed                      
    --------------------------------------------------------
     [0.005978798,-0.020522336,...-0.0022857306,-0.023699166]
    (1 row)
    ```

- Pass an array of text inputs:

    ```sql
    SELECT ai.voyageai_embed
    ( 'voyage-4-lite'
    , array['Timescale is Postgres made Powerful', 'the purple elephant sits on a red mushroom']
    );
    ```
  
- Specify the input type

  The Voyage AI by MongoDB API allows setting the `input_type` to `"document"`, or
  `"query"`, (or unset). Correctly setting this value should enhance retrieval
  quality:

    ```sql
    SELECT ai.voyageai_embed
    ( 'voyage-4-lite'
    , 'A query'
    , input_type => 'query'
    );
    ```

### Rerank

Reorder documents by their relevance to a query with a
[reranker](https://docs.voyageai.com/docs/reranker). The recommended models are
`rerank-3` and `rerank-3-lite`; `rerank-2.5` and `rerank-2.5-lite` are also
available.

- Rerank an array of documents and get one row per document, with the `index` of
  the document in the input array, the `document` and its `relevance_score`.
  Use `top_k` to return only the most relevant documents:

    ```sql
    SELECT *
    FROM ai.voyageai_rerank_simple
    ( 'rerank-3'
    , 'What are best practices for healthy eating?'
    , array
      [ 'Maintaining a healthy diet can be challenging for busy professionals'
      , 'Cloud computing has revolutionized the way businesses operate'
      , 'PostgreSQL is a powerful, open source object-relational database system'
      ]
    , top_k => 2
    )
    ORDER BY relevance_score DESC;
    ```

- `ai.voyageai_rerank` takes the same arguments and returns the whole response
  as `jsonb`.
