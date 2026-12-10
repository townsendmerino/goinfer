- **The module download no longer carries test data.** `testdata/` directories and `docs/` are left out of the root
  module's zip, so `go get` fetches far less and no longer brings test model files that security scanners flag. The
  tiny random-weight checkpoints the GPU backends' self-test embeds (`decoder/selftestdata`) still ship. Running
  goinfer's own tests from the module cache no longer works; run them from a checkout.
  ([#1546](https://github.com/townsendmerino/goinfer/issues/1546))
