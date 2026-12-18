- **The memory check prices a GGUF's embedding and output head at the precision they load at.** At `int4` and `int4mix` they are
  held at int8, but the check priced them at int4, so it came in up to 17% under what an `int4` model holds. A model that only just
  fitted may now get a shorter context or be refused. An int4 head (`--embed-int4`) is priced at int4, as it loads.
