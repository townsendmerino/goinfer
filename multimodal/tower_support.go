package multimodal

import (
	"slices"
	"sync"
)

// Which GPU towers each backend's build registers, declared once, here. The README and docs/multimodal.md support
// table's tower cells are computed from this declaration (decoder's support-table drift test), and each backend
// module's test proves its live registrations equal its row, so a tower added or dropped without the table following
// fails a test rather than a reader.

// Tower families, as the support table and the declaration name them.
const (
	TowerSigLIP          = "siglip"          // Gemma 3's SigLIP (aikit vision.RegisterResident)
	TowerQwen25VL        = "qwen2.5-vl"      // Qwen2.5-VL's ViT (aikit vision.RegisterQwenResident)
	TowerQwen3           = "qwen3"           // the Qwen3.5+ and Qwen3-VL grid tower (RegisterQwen3Tower)
	TowerGlmOcr          = "glm-ocr"         // GLM-OCR's grid tower (RegisterGlmOcrTower)
	TowerGemma4          = "gemma4-vision"   // Gemma 4's vision tower (RegisterGemma4Tower)
	TowerPixtral         = "pixtral"         // Ministral 3's Pixtral tower (CPU only, no backend declares it)
	TowerSiglip2NaFlex   = "siglip2-naflex"  // LFM2-VL's SigLIP2 NaFlex tower (CPU only, no backend declares it)
	TowerGemma4Audio     = "gemma4-audio"    // Gemma 4's audio tower (embeddinggemma2.RegisterAudioAccelerator)
	TowerEmbeddingGemma2 = "embeddinggemma2" // EmbeddingGemma 2's text accelerator (embeddinggemma2.RegisterAccelerator)
	TowerWhisper         = "whisper"         // the Whisper-style audio encoder, Whisper's and Voxtral's (RegisterWhisperDevice)
	TowerQwenASR         = "qwen3-asr"       // Qwen3-ASR's audio encoder layers (RegisterQwenASRDevice)
)

// declaredTowers is, per backend (decoder's backend names), the tower families its build registers a GPU tower for.
var declaredTowers = map[string][]string{
	"metal":  {TowerSigLIP, TowerQwen25VL, TowerQwen3, TowerGlmOcr, TowerGemma4, TowerGemma4Audio, TowerEmbeddingGemma2, TowerWhisper, TowerQwenASR},
	"cuda":   {TowerSigLIP, TowerQwen25VL, TowerQwen3, TowerGlmOcr, TowerGemma4, TowerGemma4Audio, TowerWhisper, TowerQwenASR},
	"webgpu": {TowerSigLIP, TowerQwen25VL, TowerGemma4, TowerQwen3, TowerGlmOcr},
}

// declaredWhisperDecoders is the backends whose build registers a Whisper decoder device (whisper.RegisterDevice); the
// decoder half of the support table's Whisper row. Each backend module's test proves its live registrations equal it.
var declaredWhisperDecoders = []string{"cuda", "metal"}

// WhisperDecoderDeclared reports whether backend's build declares a device for Whisper's decoder.
func WhisperDecoderDeclared(backend string) bool {
	return slices.Contains(declaredWhisperDecoders, backend)
}

// DeclaredTowers returns the tower families backend's build declares, sorted.
func DeclaredTowers(backend string) []string {
	t := slices.Clone(declaredTowers[backend])
	slices.Sort(t)
	return t
}

// DeclaredTower reports whether backend's build declares a GPU tower for family.
func DeclaredTower(backend, family string) bool {
	return slices.Contains(declaredTowers[backend], family)
}

// DefaultTowerOnDevice reports whether backend runs family's tower on the device when the user asks for nothing: every tower
// the build declares (DeclaredTower), WebGPU's included; serve's -vision-device cpu keeps a tower on the CPU.
func DefaultTowerOnDevice(backend, family string) bool {
	return DeclaredTower(backend, family)
}

var (
	residentNamesMu sync.Mutex
	residentNames   = map[string][]string{} // tower family -> device names
)

// MarkResidentTower records that device registered a resident tower for family through one of aikit's unnamed slots
// (vision.RegisterResident for SigLIP, vision.RegisterQwenResident for Qwen2.5-VL), which cannot be asked what is
// registered. A backend's init calls it beside the aikit registration.
func MarkResidentTower(family, device string) {
	residentNamesMu.Lock()
	defer residentNamesMu.Unlock()
	if !slices.Contains(residentNames[family], device) {
		residentNames[family] = append(residentNames[family], device)
	}
}

// ResidentTowers lists the devices that marked a resident tower for family, sorted.
func ResidentTowers(family string) []string {
	residentNamesMu.Lock()
	defer residentNamesMu.Unlock()
	n := slices.Clone(residentNames[family])
	slices.Sort(n)
	return n
}

// LiveTowers is the tower families a build has registered for device, from the live registries: the named ones
// (Gemma4Towers, Qwen3Towers, GlmOcrTowers, WhisperDevices, QwenASRDevices) and the resident marks (MarkResidentTower), plus extra (the embeddinggemma2
// accelerators, which this package cannot import, passed by the caller), sorted. Each backend module's tower-declaration test compares it
// with DeclaredTowers.
func LiveTowers(device string, extra ...string) []string {
	var t []string
	add := func(family string, names []string) {
		if slices.Contains(names, device) {
			t = append(t, family)
		}
	}
	add(TowerSigLIP, ResidentTowers(TowerSigLIP))
	add(TowerQwen25VL, ResidentTowers(TowerQwen25VL))
	add(TowerQwen3, Qwen3Towers())
	add(TowerGlmOcr, GlmOcrTowers())
	add(TowerGemma4, Gemma4Towers())
	add(TowerWhisper, WhisperDevices())
	add(TowerQwenASR, QwenASRDevices())
	t = append(t, extra...)
	slices.Sort(t)
	return t
}

// TowerDrift compares a build's live towers with a declaration: the families declared but not registered, and those
// registered but not declared. Both empty means the support table's tower cells for that backend are true.
func TowerDrift(live, declared []string) (missing, undeclared []string) {
	for _, d := range declared {
		if !slices.Contains(live, d) {
			missing = append(missing, d)
		}
	}
	for _, l := range live {
		if !slices.Contains(declared, l) {
			undeclared = append(undeclared, l)
		}
	}
	return missing, undeclared
}
