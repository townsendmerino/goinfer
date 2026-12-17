#!/usr/bin/env python3
"""Write the weights of Silero VAD v5's 16 kHz branch as goinfer's internal/runtime/vad reads them.

Reads silero_vad.onnx (snakers4/silero-vad v5.1.2, src/silero_vad/data/, sha256 2623a295...788f) and writes the
tensors, float32 little-endian, gzip-compressed, in this order: encoder.0-3 reparam_conv weight and bias, decoder.rnn
weight_ih, weight_hh, bias_ih, bias_hh, decoder.decoder.2 weight and bias. The STFT basis is not written: it is a
periodic-Hann-windowed DFT, which the Go code builds.

    python3 silero_extract.py silero_vad.onnx internal/runtime/vad/silero_vad_v5_16k.f32.gz
"""
import gzip
import hashlib
import sys

import numpy as np
import onnx
from onnx import numpy_helper

ORDER = [f"encoder.{i}.reparam_conv.{p}" for i in range(4) for p in ("weight", "bias")] + [
    "decoder.rnn.weight_ih", "decoder.rnn.weight_hh", "decoder.rnn.bias_ih", "decoder.rnn.bias_hh",
    "decoder.decoder.2.weight", "decoder.decoder.2.bias"]
SHA256 = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f"


def main(src, out):
    raw = open(src, "rb").read()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "not silero_vad.onnx v5.1.2"
    m = onnx.load_from_string(raw)
    top = [n for n in m.graph.node if n.op_type == "If"][0]
    branch = {a.name: a.g for a in top.attribute}["then_branch"]  # sr == 16000
    w = {}
    for n in branch.node:
        if n.op_type == "Constant":
            w[n.output[0].replace("If_0_then_branch__Inline_0__", "")] = numpy_helper.to_array(n.attribute[0].t)
    blob = b"".join(np.ascontiguousarray(w[k], dtype="<f4").tobytes() for k in ORDER)
    with gzip.GzipFile(out, "wb", mtime=0) as f:
        f.write(blob)
    print(len(blob) // 4, "floats", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:3])
