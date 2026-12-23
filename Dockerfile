# syntax=docker/dockerfile:1
#
# The CPU build of goinfer-serve and goinfer-chat: static binaries on a small base, run as a user without privileges.
# docs/server.md, "Running in a container", says how to run it. internal/app/serveapp/dockerfile_test.go holds this file
# to the server's flags and routes, go.mod's toolchain and the packages the binaries are built from.

FROM golang:1.27.5-alpine AS build
WORKDIR /src
ENV CGO_ENABLED=0 GOWORK=off
COPY go.mod go.sum ./
RUN go mod download
COPY . .
# VERSION is what --version prints. The build context has no .git to read it from.
ARG VERSION=
RUN go build -trimpath -ldflags "-s -w -X github.com/townsendmerino/goinfer/internal/app/serveapp.injectedVersion=${VERSION}" -o /out/goinfer-serve ./cmd/serve
RUN go build -trimpath -ldflags "-s -w -X github.com/townsendmerino/goinfer/internal/app/chatapp.injectedVersion=${VERSION}" -o /out/goinfer-chat ./demo/chat

FROM alpine:3.23
# The certificates are for https://huggingface.co (hf: and demo: model references).
RUN apk add --no-cache ca-certificates \
	&& adduser -D -u 10001 goinfer \
	&& mkdir /models && chown goinfer:goinfer /models
COPY --from=build /out/goinfer-serve /out/goinfer-chat /usr/local/bin/
COPY LICENSE NOTICE THIRD_PARTY_LICENSES.md /usr/share/doc/goinfer/
USER goinfer
# Pulled models and the .giw sidecars beside them land under $XDG_CACHE_HOME/goinfer/models.
ENV XDG_CACHE_HOME=/models
VOLUME /models
EXPOSE 8080
# The listener opens once the model has loaded, and a first run may download it: no check fails the container before that.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30m --start-interval=5s \
	CMD wget -q -O /dev/null --header "Authorization: Bearer $GOINFER_API_KEY" http://127.0.0.1:8080/health
# The server refuses this address without an API key: set GOINFER_API_KEY. Arguments to `docker run` replace CMD.
ENTRYPOINT ["goinfer-serve", "-addr", "0.0.0.0:8080"]
CMD ["-web"]
