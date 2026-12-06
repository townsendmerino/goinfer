- **`serve`: wire-format fixes on the OpenAI and Responses routes.** Several change what a request returns:
  - `/v1/responses` with `tools`, where the model answers in prose: the stored turn that `previous_response_id`
    continues from now holds that prose. Before, it held an empty assistant message, so the continuation's prompt lost the reply.
  - `/v1/responses` with `previous_response_id` and `instructions`: the new `instructions` now apply and the earlier
    response's do not, as in OpenAI's API. Before, the new ones were dropped and the first request's were replayed.
    A continuation that sends no `instructions` now runs with none; before, it replayed the first request's. A client
    that sends `instructions` once and then only `previous_response_id` must now send them on every request.
  - `/v1/chat/completions` with `tools` and `logprobs: true` now returns `choices[0].logprobs`, as the text route does.
    With `stream: true` as well, it is now refused with 400, as on the text route. Before, it was admitted and the
    logprobs were dropped.
  - An operator-cancelled streamed chat turn with `tools` now ends with a `finish_reason` chunk, as the text route's does.
  - `stop` of any shape other than a string or an array of strings (for example `"stop": 42` or `["END", 5]`) now answers
    400. Before, it answered 200 and generated as if no stop (or only the string entries) had been given.
  - An empty-string input to a decoder-backed `/v1/embeddings` model now answers 400 instead of 500.
  - A generation that fails midway through a streamed `/v1/responses` turn with tools is now reported as a Responses
    `error` event, as it already was without tools, instead of a Chat Completions error frame.
