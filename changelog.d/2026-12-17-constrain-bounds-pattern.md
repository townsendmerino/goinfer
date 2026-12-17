- **`constrain`: integer bounds, string length and `pattern`, and larger objects and enums.** A JSON Schema may now give
  an integer `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum`, and a string `minLength`, `maxLength` and a
  `pattern` (RE2 syntax, matched anywhere unless anchored), on every route that takes a schema and in tool arguments;
  each was a 400 before. `GrammarFromStruct` bounds an `int8`/`int16`/`int32` and `uint8`/`uint16`/`uint32` field to
  its range, so `json.Unmarshal` cannot overflow it. An object may declare 256 properties (was 64) and an enum list
  1,024 values (was 64). A string held to a length or pattern is written as valid UTF-8 with the short escapes only, and
  a pattern whose automaton passes 1,024 states is refused.
