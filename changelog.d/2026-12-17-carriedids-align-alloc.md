- **serve: a long conversation's next turn no longer waits on the reply cache.** Matching the turn against cached replies allocated a
  buffer the size of the reply at every start it tried; on a 60K-token tool-calling conversation that grew to tens of seconds of
  allocation and garbage collection before prefill began, with the GPU idle. The buffer now grows with the match.
