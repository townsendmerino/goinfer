- **An unload during idle demotion no longer ends the server.** With `--kv-idle-demote` set, a model unloaded while the
  demoter was sweeping (by `/admin/models/unload`, the web UI or `--keep-alive`) could end the process with a nil
  dereference, and the same could happen to the session checkpoint at shutdown. The unload now releases the model's
  sessions under their lock, and the demoter, the shutdown checkpoint and a load's session restore skip a model that
  was unloaded under them.
