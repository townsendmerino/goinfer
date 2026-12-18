- **`POST /v1/rerank` orders documents by how well they answer a query.** It takes the request Cohere, Jina and vLLM share and
  scores each document with the generative model being served: its probability of "yes" against "no", from one prefill per
  document with the query's part shared, and no decode. Experimental. See `docs/server.md`.
