#!/usr/bin/env python3
"""The reference arm of IS-C1's word-timestamp gate (G-C1w, REGISTRATION.md beside this file).

transformers' generate(return_timestamps=True, return_token_timestamps=True, return_segments=True) over 16 kHz mono
WAVs with the feature extractor's attention mask, float32 on the CPU, greedy, the language detected, and the ASR
pipeline's own word collation (tokenization_whisper._decode_asr with return_timestamps="word") over its tokens and token
timestamps: the words with their start and end, the generated token ids and their token timestamps. Writes {clip id: {"text", "words": [[word, start, end], ...], "tokens", "token_timestamps"}}
with the versions that produced it. With no clip ids: every clip of refs.json, then "composite", the clips in id order
concatenated until the total first reaches 60 s (long form).

    python3 words_ref.py ~/models/whisper-small ~/models/librispeech-dummy OUT.json [clip id ...]
"""
import json
import sys
import wave

import numpy as np
import torch
import transformers
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from transformers.models.whisper.tokenization_whisper import _decode_asr


def read_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "16 kHz mono 16-bit WAV"
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def main(ckpt, clip_dir, out, *ids):
    torch.set_num_threads(4)
    proc = WhisperProcessor.from_pretrained(ckpt)
    model = WhisperForConditionalGeneration.from_pretrained(ckpt, dtype=torch.float32, attn_implementation="eager").eval()
    composite = []
    if not ids:
        ids = sorted(json.load(open(f"{clip_dir}/refs.json")))
        for cid in ids:
            composite.append(read_wav(f"{clip_dir}/{cid}.wav"))
            if sum(len(c) for c in composite) >= 60 * 16000:
                break
        ids = ids + ["composite"]
    rec = {"checkpoint": ckpt.rstrip("/").split("/")[-1], "transformers": transformers.__version__, "torch": torch.__version__,
           "dtype": "float32", "device": "cpu", "decoding": "generate(return_timestamps, return_token_timestamps, attention_mask), greedy, language detected; _decode_asr(return_timestamps='word')", "clips": {}}
    for cid in ids:
        x = np.concatenate(composite) if cid == "composite" else read_wav(f"{clip_dir}/{cid}.wav")
        with torch.no_grad():
            long = len(x) > 30 * 16000
            feats = proc(x, sampling_rate=16000, return_tensors="pt", return_attention_mask=True,
                         **({"truncation": False, "padding": "longest"} if long else {}))
            g = model.generate(feats.input_features, attention_mask=feats.attention_mask, task="transcribe", return_timestamps=True,
                               return_token_timestamps=True, return_segments=True)
        # g["token_timestamps"] is each window's own times without the window's start (transformers 5.11's
        # _pad_to_max_length joins result["token_timestamps"], not the segments' offset copies); the segments carry the
        # times _retrieve_segment offset, so they are joined here. On one window the two are the same.
        segs = g["segments"][0]
        tt = torch.cat([s["token_timestamps"] for s in segs])[None] if segs else g["token_timestamps"]
        assert tt.shape[-1] == g["sequences"].shape[-1], (tt.shape, g["sequences"].shape)
        text, chunks = _decode_asr(proc.tokenizer, [{"tokens": g["sequences"], "token_timestamps": tt}],
                                   return_timestamps="word", return_language=False, time_precision=0.02)
        rec["clips"][cid] = {
            "text": text,
            "words": [[c["text"], c["timestamp"][0], c["timestamp"][1]] for c in chunks["chunks"]],
            "tokens": g["sequences"][0].tolist(),
            "token_timestamps": [round(float(v), 6) for v in tt[0].tolist()],
        }
        print(cid, len(rec["clips"][cid]["words"]), "words", flush=True)
    with open(out, "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
