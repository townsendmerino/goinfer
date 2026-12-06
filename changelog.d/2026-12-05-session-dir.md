- **serve: each model entry gets its own `-session-dir` folder.** Two entries loaded from the same file and quant under
  different served names (an admin or web-UI load of a model already loaded under another name) shared one folder, so
  the second load's `-kv-idle-demote` set-up deleted the first entry's demoted sessions, their demoted blobs could
  overwrite each other, and one entry's checkpoint removed the other's. The folder under `-session-dir` is now named by
  the file, quant and served name together. Checkpoints written by an older build are not read (they are a cache: the
  first start after upgrading prefills cold), and the folders an older build left under `-session-dir` can be deleted.
