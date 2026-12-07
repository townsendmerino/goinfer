- **`goinfer-chat cache prune-sidecars` now removes an old-format sidecar's companion files with it.** A `.giw` sidecar
  can have files written beside it under its name: its `.verified` marker, a `.lora.json` adapter record (and that
  record's `.lora.json.tmp` write temp), a `.wscales` weight-scales marker, and a `.replaced-*` copy a publish moved
  aside. The dry run now lists them under their sidecar, `-apply` deletes them, and the space reported includes them.
  Companions left behind by an earlier prune or a manual delete, whose old-format sidecar is already gone, are found and
  removed the same way. A companion that cannot be deleted is reported as FAILED and the rest still go; the closing
  summary counts what was removed, what failed, what was not tried because its sidecar could not be removed and what
  was already gone, and counts a file hard-linked under two removed names once. The companions of this build's
  sidecars, of newer or unversioned ones and of hand-named bundles are never touched.
  In the Experimental `pull` package, `StaleSidecar.Marker` is replaced by `StaleSidecar.Companions` (a list of the new
  `Companion` type), and `StaleSidecar.Absent` marks an entry whose sidecar is already gone. `RemoveStaleSidecar` refuses
  a sidecar path that is not clean and a companion path that is not the sidecar's path plus a name tail.
