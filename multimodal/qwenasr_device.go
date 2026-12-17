package multimodal

import (
	"fmt"
	"maps"
	"slices"
	"sync"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// Qwen3-ASR's encoder layer stack on a device: a backend module registers a factory from its init, and a caller that loaded an
// encoder asks for the named device and hands it to QwenASREncoder.SetDevice.

var (
	qwenASRDevMu sync.Mutex
	qwenASRDevs  = map[string]func(*audio.QwenASREncoder) (audio.QwenASRDevice, error){}
)

// RegisterQwenASRDevice makes a device encoder available by name, from a backend module's init.
func RegisterQwenASRDevice(name string, factory func(*audio.QwenASREncoder) (audio.QwenASRDevice, error)) {
	qwenASRDevMu.Lock()
	defer qwenASRDevMu.Unlock()
	qwenASRDevs[name] = factory
}

// QwenASRDevices lists the registered device names, sorted.
func QwenASRDevices() []string {
	qwenASRDevMu.Lock()
	defer qwenASRDevMu.Unlock()
	return slices.Sorted(maps.Keys(qwenASRDevs))
}

// UseQwenASRDevice builds the named device over a loaded encoder and sets it on enc. An error (no such registration, or the
// device declining: no memory, no kernel) leaves enc on the CPU, and the caller names the fallback.
func UseQwenASRDevice(name string, enc *audio.QwenASREncoder) (audio.QwenASRDevice, error) {
	qwenASRDevMu.Lock()
	f, ok := qwenASRDevs[name]
	qwenASRDevMu.Unlock()
	if !ok {
		return nil, fmt.Errorf("multimodal: no %q Qwen3-ASR encoder in this binary (registered: %v)", name, QwenASRDevices())
	}
	d, err := f(enc)
	if err != nil {
		return nil, err
	}
	enc.SetDevice(d)
	return d, nil
}
