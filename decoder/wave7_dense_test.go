package decoder

import "testing"

func TestStablelmTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "stablelm", "testdata/stablelm-tiny", "testdata/stablelm_tiny_text_golden.json")
}

func TestOlmoTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "olmo", "testdata/olmo-tiny", "testdata/olmo_tiny_text_golden.json")
}

func TestHunyuanV1DenseTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "hunyuan_v1_dense", "testdata/hunyuan-dense-tiny", "testdata/hunyuan_v1_dense_tiny_text_golden.json")
}
