- **serve: each model entry gets its own `-session-dir` folder.** Two entries loaded from the same file and quant under
  different served names (an admin or web-UI load of a model already loaded under another name) shared one folder, so
  the second load's `-kv-idle-demote` set-up deleted the first entry's demoted sessions, their demoted blobs could
  overwrite each other, and one entry's checkpoint removed the other's. The folder under `-session-dir` is now named by
  the file, quant and served name together. Checkpoints written by an older build, in the folder named by file and quant
  alone, are still read on the next start; new ones are written to the entry's own folder, and the old folder is left
  as it is (delete it once the new one holds checkpoints).
