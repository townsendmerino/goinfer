- **A load says when old `.giw` sidecars are taking up the pull cache.** When goinfer-serve or goinfer-chat has just written a sidecar there
  and those in older formats hold more than 1 GiB, it logs how much, and the `goinfer-chat cache prune-sidecars` commands
  that list and delete them. It deletes nothing itself, since an older build may still use them, and it says nothing about
  models outside the pull cache.
