- **The memory check prices an `int4mix` model's attention at int8, as it loads.** It priced every layer at int4, so it came in 5 to
  19% under what the model holds. An `int4mix` GGUF that only just fitted may now get a shorter context or be refused.
