package decoder

import "testing"

func TestOlmoeTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "olmoe", "testdata/olmoe-tiny", "testdata/olmoe_tiny_text_golden.json")
}

func TestDots1Tiny_textParity(t *testing.T) {
	runTinyTextParity(t, "dots1", "testdata/dots1-tiny", "testdata/dots1_tiny_text_golden.json")
}

func TestGlmTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "glm", "testdata/glm1-tiny", "testdata/glm_tiny_text_golden.json")
}

func TestHunyuanV1MoeTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "hunyuan_v1_moe", "testdata/hunyuan-moe-tiny", "testdata/hunyuan_v1_moe_tiny_text_golden.json")
}
