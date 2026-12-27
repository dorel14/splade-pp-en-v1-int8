"""Build the INT8 SPLADE++ v1 model folder that is published to Hugging Face.

Downloads the FP32 ONNX export of prithivida/Splade_PP_en_v1 (Qdrant's copy),
at a pinned revision, quantizes its MatMul weights to INT8 per channel with
dynamic activations, and writes the folder to upload:

    dist/
      model.onnx               INT8 (about 205 MB)
      tokenizer.json, tokenizer_config.json, special_tokens_map.json,
      config.json, vocab.txt   copied unchanged
      README.md                the Hugging Face model card (model_card.md)
      LICENSE, NOTICE
      build_manifest.json      source revision, tool versions, SHA-256

Usage:  python scripts/build.py [--out dist]

Author: David Orel
SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parent.parent
SOURCE_REPO = "Qdrant/Splade_PP_en_v1"
# Pinned so that a rebuild gives the same file. Update on purpose only.
SOURCE_REVISION = "600ce23fd7611e71694fcf724f46778f1ad24c1c"
COPIED = [
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "config.json",
    "vocab.txt",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "dist")
    ap.add_argument("--cache", type=Path, default=ROOT / ".cache",
                    help="where the FP32 source is downloaded")
    args = ap.parse_args()

    out: Path = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    def fetch(name: str) -> Path:
        return Path(hf_hub_download(SOURCE_REPO, name, revision=SOURCE_REVISION,
                                    cache_dir=str(args.cache)))

    fp32 = fetch("model.onnx")
    print(f"quantizing {fp32} ({fp32.stat().st_size / 1e6:.0f} MB)", flush=True)
    quantize_dynamic(
        fp32,
        out / "model.onnx",
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["MatMul"],
    )
    for name in COPIED:
        shutil.copy(fetch(name), out / name)
    shutil.copy(ROOT / "model_card.md", out / "README.md")
    shutil.copy(ROOT / "LICENSE", out / "LICENSE")
    shutil.copy(ROOT / "NOTICE", out / "NOTICE")

    manifest = {
        "source": {"repo": SOURCE_REPO, "revision": SOURCE_REVISION,
                   "model_sha256": sha256(fp32)},
        "quantization": {"method": "onnxruntime.quantization.quantize_dynamic",
                         "weight_type": "QInt8", "per_channel": True,
                         "op_types_to_quantize": ["MatMul"]},
        "tools": {p: version(p) for p in ("onnxruntime", "onnx", "numpy")},
        "python": sys.version.split()[0],
        "files": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                             encoding="utf-8")
    size = (out / "model.onnx").stat().st_size / 1e6
    print(f"wrote {out} (model.onnx {size:.0f} MB, "
          f"sha256 {manifest['files']['model.onnx'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
