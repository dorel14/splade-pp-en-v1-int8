"""Check the built INT8 model against the FP32 source before it is published.

Encodes a fixed set of English texts with both models through ONNX Runtime,
one text per run (SPLADE: log(1 + relu(logits)), max over the tokens), and
fails unless:

  * the INT8 graph uses DynamicQuantizeLinear (libembedding then runs one
    text per call, so a vector never depends on its neighbours);
  * the mean cosine between INT8 and FP32 vectors is at least 0.99, and the
    lowest at least 0.97;
  * the ten heaviest terms of each text overlap by at least 7 on average.

Usage:  python scripts/check.py [--dist dist]

Author: David Orel
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build import ROOT, SOURCE_REPO, SOURCE_REVISION  # noqa: E402

TEXTS = [
    "What is the capital of France?",
    "Paris is the capital and most populous city of France.",
    "The mitochondria is the powerhouse of the cell.",
    "Aspirin reduces the risk of heart attack in some patients.",
    "How do I reset my router to factory settings?",
    "Hold the reset button for ten seconds until the lights blink.",
    "Python lists are mutable, tuples are not.",
    "A sparse retrieval model assigns weights to vocabulary terms.",
    "The 2008 financial crisis started in the US housing market.",
    "Vaccines train the immune system to recognise a pathogen.",
    "Glaciers are retreating in most mountain ranges of the world.",
    "The quick brown fox jumps over the lazy dog.",
    "Interest rates affect the price of government bonds.",
    "Photosynthesis converts light energy into chemical energy.",
    "Use a torque wrench to tighten the wheel nuts evenly.",
    "Insulin resistance is a key feature of type 2 diabetes.",
    "SQL joins combine rows from two or more tables.",
    "The Treaty of Versailles ended the First World War in 1919.",
    "Coffee contains caffeine, a central nervous system stimulant.",
    "Dark matter does not emit, absorb or reflect light.",
    ("Bone marrow transplants replace damaged blood-forming cells with healthy ones, "
     "and the donor must be a close genetic match to avoid graft-versus-host "
     "disease, in which donor immune cells attack the recipient's tissues."),
    ("The library keeps one ONNX session per model and runs a dynamically "
     "quantized graph one input at a time, because the int8 scale of each "
     "activation is computed over the whole batch."),
]


def encoder(path: Path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}

    def encode(ids: list[int]) -> np.ndarray:
        x = np.array([ids], dtype=np.int64)
        feeds = {"input_ids": x, "attention_mask": np.ones_like(x)}
        if "token_type_ids" in names:
            feeds["token_type_ids"] = np.zeros_like(x)
        logits = sess.run(None, feeds)[0][0]          # [tokens, vocab]
        return np.log1p(np.maximum(logits, 0)).max(axis=0)

    return encode


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dist", type=Path, default=ROOT / "dist")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache")
    args = ap.parse_args()

    int8_path = args.dist / "model.onnx"
    ops = {n.op_type for n in onnx.load(str(int8_path), load_external_data=False).graph.node}
    dynamic = "DynamicQuantizeLinear" in ops

    fp32_path = Path(hf_hub_download(SOURCE_REPO, "model.onnx", revision=SOURCE_REVISION,
                                     cache_dir=str(args.cache)))
    tok = Tokenizer.from_file(str(args.dist / "tokenizer.json"))
    tok.no_padding()
    tok.enable_truncation(512)
    enc32, enc8 = encoder(fp32_path), encoder(int8_path)

    cosines, overlaps = [], []
    for text in TEXTS:
        ids = tok.encode(text).ids
        a, b = enc32(ids), enc8(ids)
        cosines.append(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))))
        top_a, top_b = set(np.argsort(-a)[:10]), set(np.argsort(-b)[:10])
        overlaps.append(len(top_a & top_b))

    report = {
        "dynamic_quantize_linear": dynamic,
        "texts": len(TEXTS),
        "cosine_mean": round(float(np.mean(cosines)), 5),
        "cosine_min": round(float(np.min(cosines)), 5),
        "top10_overlap_mean": round(float(np.mean(overlaps)), 2),
    }
    ok = (dynamic and report["cosine_mean"] >= 0.99 and report["cosine_min"] >= 0.97
          and report["top10_overlap_mean"] >= 7)
    report["passed"] = ok
    print(json.dumps(report, indent=2))
    (args.dist / "check_report.json").write_text(json.dumps(report, indent=2) + "\n",
                                                 encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
