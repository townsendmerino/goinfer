- **`decoder.EnsureCachedGIW` and the `decoder.SidecarRefusal` alias are removed** (both Experimental). `decoder.Load` builds
  a `.gguf`'s sidecar itself by default; a caller that wants the file without loading it calls `decoder.SidecarPathIfFresh`,
  then `decoder.TranscodeGIW` to `decoder.SidecarPath` when it is not fresh. No behavior changed.
