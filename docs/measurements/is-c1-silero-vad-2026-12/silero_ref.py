#!/usr/bin/env python3
"""The reference arm of IS-C1's VAD gate (G-C1v, REGISTRATION.md beside this file).

silero_vad.onnx (snakers4/silero-vad v5.1.2, sha256 2623a295...788f) run by onnxruntime on the CPU, through the project's
streaming wrapper semantics and its get_speech_timestamps at the defaults. Both are copied below from the project's
src/silero_vad/utils_vad.py at v5.1.2 (MIT, Copyright (c) 2020-present Silero Team), the 16 kHz path only, numpy in
place of torch: OnnxWrapper.__call__ (a 64-sample context carried, the state carried) and get_speech_timestamps (the
last partial frame zero-padded, then the segmenting loop and padding, unchanged).

Inputs: every clip of refs.json, then "built", the clip the Go test builds (2 s of zeros, clip 1272-128104-0000, 3 s
of LCG noise at amplitude 0.01, clip 1272-128104-0001, 2 s of zeros).

    python3 silero_ref.py silero_vad.onnx ~/models/librispeech-dummy OUT.json
"""
import hashlib
import json
import sys
import wave

import numpy as np
import onnxruntime

SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono 16-bit WAV"
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def lcg_noise(n, amp=0.01, seed=12345):
    """The Go test's lcgNoise: x = x*1664525 + 1013904223 mod 2^32, sample = ((x>>8)/2^24*2 - 1)*amp, in float32."""
    out = np.empty(n, np.float32)
    x = seed
    for i in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        out[i] = (np.float32(x >> 8) / np.float32(1 << 24) * np.float32(2) - np.float32(1)) * np.float32(amp)
    return out


class Wrapper:
    """OnnxWrapper.__call__ at 16 kHz, batch 1."""

    def __init__(self, sess):
        self.sess = sess
        self.reset_states()

    def reset_states(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros((1, 64), np.float32)

    def __call__(self, chunk):
        x = np.concatenate([self.context, chunk[None, :]], axis=1)
        out, self.state = self.sess.run(None, {"input": x, "state": self.state, "sr": np.array(16000, dtype="int64")})
        self.context = x[..., -64:]
        return float(out[0, 0])


def get_speech_timestamps(audio, model, threshold=0.5, sampling_rate=16000, min_speech_duration_ms=250,
                          max_speech_duration_s=float("inf"), min_silence_duration_ms=100, speech_pad_ms=30, neg_threshold=None):
    window_size_samples = 512
    model.reset_states()
    min_speech_samples = sampling_rate * min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * speech_pad_ms / 1000
    max_speech_samples = sampling_rate * max_speech_duration_s - window_size_samples - 2 * speech_pad_samples
    min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sampling_rate * 98 / 1000
    audio_length_samples = len(audio)
    speech_probs = []
    for current_start_sample in range(0, audio_length_samples, window_size_samples):
        chunk = audio[current_start_sample: current_start_sample + window_size_samples]
        if len(chunk) < window_size_samples:
            chunk = np.pad(chunk, (0, int(window_size_samples - len(chunk))))
        speech_probs.append(model(chunk))
    triggered = False
    speeches = []
    current_speech = {}
    if neg_threshold is None:
        neg_threshold = threshold - 0.15
    temp_end = 0
    prev_end = next_start = 0
    for i, speech_prob in enumerate(speech_probs):
        if (speech_prob >= threshold) and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = window_size_samples * i
        if (speech_prob >= threshold) and not triggered:
            triggered = True
            current_speech['start'] = window_size_samples * i
            continue
        if triggered and (window_size_samples * i) - current_speech['start'] > max_speech_samples:
            if prev_end:
                current_speech['end'] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    current_speech['start'] = next_start
                prev_end = next_start = temp_end = 0
            else:
                current_speech['end'] = window_size_samples * i
                speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue
        if (speech_prob < neg_threshold) and triggered:
            if not temp_end:
                temp_end = window_size_samples * i
            if ((window_size_samples * i) - temp_end) > min_silence_samples_at_max_speech:
                prev_end = temp_end
            if (window_size_samples * i) - temp_end < min_silence_samples:
                continue
            else:
                current_speech['end'] = temp_end
                if (current_speech['end'] - current_speech['start']) > min_speech_samples:
                    speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue
    if current_speech and (audio_length_samples - current_speech['start']) > min_speech_samples:
        current_speech['end'] = audio_length_samples
        speeches.append(current_speech)
    for i, speech in enumerate(speeches):
        if i == 0:
            speech['start'] = int(max(0, speech['start'] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]['start'] - speech['end']
            if silence_duration < 2 * speech_pad_samples:
                speech['end'] += int(silence_duration // 2)
                speeches[i + 1]['start'] = int(max(0, speeches[i + 1]['start'] - silence_duration // 2))
            else:
                speech['end'] = int(min(audio_length_samples, speech['end'] + speech_pad_samples))
                speeches[i + 1]['start'] = int(max(0, speeches[i + 1]['start'] - speech_pad_samples))
        else:
            speech['end'] = int(min(audio_length_samples, speech['end'] + speech_pad_samples))
    return speeches, speech_probs


def main(onnx_path, clip_dir, out):
    raw = open(onnx_path, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "not silero_vad.onnx v5.1.2"
    opts = onnxruntime.SessionOptions()
    opts.inter_op_num_threads = opts.intra_op_num_threads = 1
    model = Wrapper(onnxruntime.InferenceSession(raw, providers=["CPUExecutionProvider"], sess_options=opts))
    ids = sorted(json.load(open(f"{clip_dir}/refs.json")))
    inputs = {cid: read_wav(f"{clip_dir}/{cid}.wav") for cid in ids}
    z = np.zeros(2 * 16000, np.float32)
    inputs["built"] = np.concatenate([z, inputs["1272-128104-0000"], lcg_noise(3 * 16000), inputs["1272-128104-0001"], z])
    rec = {"silero_vad": "v5.1.2", "onnxruntime": onnxruntime.__version__, "numpy": np.__version__, "inputs": {}}
    for cid, x in inputs.items():
        segs, probs = get_speech_timestamps(x, model)
        rec["inputs"][cid] = {"samples": len(x), "probs": [round(p, 8) for p in probs], "segments": [[s["start"], s["end"]] for s in segs]}
    with open(out, "w") as f:
        json.dump(rec, f, separators=(",", ":"))
        f.write("\n")
    print(len(inputs), "inputs")


if __name__ == "__main__":
    main(*sys.argv[1:4])
