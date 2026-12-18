// Package ministral3 renders Ministral 3's chat template (`[SYSTEM_PROMPT]`, `[INST]`, `[AVAILABLE_TOOLS]`) and reads its
// `[TOOL_CALLS]NAME[ARGS]{…}` calls: a curated Go port of the released Jinja template, byte for byte apart from the
// default system message, which Segments leaves out.
package ministral3
