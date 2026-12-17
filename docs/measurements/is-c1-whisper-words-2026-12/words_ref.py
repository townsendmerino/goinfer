#!/usr/bin/env python3
"""The reference arm of IS-C1's word-timestamp gate (G-C1w, REGISTRATION.md beside this file).

transformers' ASR pipeline with return_timestamps="word" over 16 kHz mono WAVs, float32 on the CPU, greedy, the language
detected: the words with their start and end, and, from the same generate call the pipeline makes, the generated token
ids and their token timestamps. Writes {clip id: {"text", "words": [[word, start, end], ...], "tokens", "token_timestamps"}}
with the versions that produced it.

    python3 words_ref.py ~/models/whisper-small ~/models/librispeech-dummy OUT.json [clip id ...]
"""
import json
import sys
import wave

import numpy as np
import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor, pipeline


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono 16-bit WAV"
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def main(ckpt, clip_dir, out, *ids):
    torch.set_num_threads(4)
    proc = WhisperProcessor.from_pretrained(ckpt)
    model = WhisperForConditionalGeneration.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="eager").eval()
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer, feature_extractor=proc.feature_extractor, device="cpu")
    if not ids:
        ids = sorted(json.load(open(f"{clip_dir}/refs.json")))
    rec = {"checkpoint": ckpt.rstrip("/").split("/")[-1], "transformers": transformers.__version__, "torch": torch.__version__,
           "dtype": "float32", "device": "cpu", "decoding": "pipeline return_timestamps='word', greedy, language detected", "clips": {}}
    for cid in ids:
        x = read_wav(f"{clip_dir}/{cid}.wav")
        with torch.no_grad():
            r = asr(x.copy(), return_timestamps="word", generate_kwargs={"task": "transcribe"})
            feats = proc(x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
            g = model.generate(feats.input_features, attention_mask=feats.attention_mask, task="transcribe", return_timestamps=True,
                               return_token_timestamps=True, return_segments=True)
        rec["clips"][cid] = {
            "text": r["text"],
            "words": [[c["text"], c["timestamp"][0], c["timestamp"][1]] for c in r["chunks"]],
            "tokens": g["sequences"][0].tolist(),
            "token_timestamps": [round(float(v), 6) for v in g["token_timestamps"][0].tolist()],
        }
        print(cid, len(rec["clips"][cid]["words"]), "words", flush=True)
    with open(out, "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
