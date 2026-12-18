- **`constrain`: `allOf`, `not`, and bounds on a `number`.** A JSON Schema may now use `allOf` (its branches, `$ref`s
  included, are merged when the schema is compiled, and branches that contradict each other are refused with the reason),
  `not` around a type, an `enum` or a `const`, and `minimum`, `maximum`, `exclusiveMinimum` and `exclusiveMaximum` on a
  `number`, on every route that takes a schema; each was a 400 before. A bounded number is written as a plain decimal of
  at most 15 digits. A `number` with `minimum: 0` beside a `maximum` was compiled with the maximum dropped; both now hold.
  Tool arguments are held as before: these keywords are left to the tool there.
