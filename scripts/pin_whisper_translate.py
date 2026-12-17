#!/usr/bin/env python3
"""Pin transformers' greedy Whisper translation of one clip, for the translate check in
internal/runtime/whisper (TestWhisperSmall_translate).

Short-form generate on the CPU in float32, the language detected, return_timestamps off: the same call as
Transcriber.Transcribe(samples, "", task). Writes the prompt, the generated ids and the decoded text for task
"translate", and the same for "transcribe", with the versions that produced them.

    python3 scripts/pin_whisper_translate.py ~/models/whisper-small \
        testdata/speech/mls-french-1649-1902-000115.wav testdata/speech/mls-french-1649-1902-000115.whisper-small.json
"""
import json
import sys
import wave

import numpy as np
import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor


def main(ckpt, wav_path, out):
    with wave.open(wav_path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono 16-bit WAV"
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    samples = pcm.astype(np.float32) / 32768.0
    proc = WhisperProcessor.from_pretrained(ckpt)
    model = WhisperForConditionalGeneration.from_pretrained(ckpt, torch_dtype=torch.float32).eval()
    feats = proc(samples, sampling_rate=16000, return_tensors="pt").input_features
    rec = {
        "checkpoint": ckpt.rstrip("/").split("/")[-1],
        "clip": wav_path.split("/")[-1],
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": "float32",
        "device": "cpu",
        "decoding": "greedy, short-form, language detected, no timestamps",
    }
    for task in ("translate", "transcribe"):
        with torch.no_grad():
            seq = model.generate(feats, task=task, do_sample=False, num_beams=1, return_timestamps=False)
        ids = seq[0].tolist()
        rec[task] = {"sequence": ids, "text": proc.batch_decode(seq, skip_special_tokens=True)[0]}
    with open(out, "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps({t: rec[t]["text"] for t in ("translate", "transcribe")}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:4])
