package decoder

import "testing"

func TestArceeTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "arcee", "testdata/arcee-tiny", "testdata/arcee_tiny_text_golden.json")
}

func TestSeedOssTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "seed_oss", "testdata/seed-oss-tiny", "testdata/seed_oss_tiny_text_golden.json")
}

func TestErnie45Tiny_textParity(t *testing.T) {
	runTinyTextParity(t, "ernie4_5", "testdata/ernie4-5-tiny", "testdata/ernie4_5_tiny_text_golden.json")
}

func TestHeliumTiny_textParity(t *testing.T) {
	runTinyTextParity(t, "helium", "testdata/helium-tiny", "testdata/helium_tiny_text_golden.json")
}
