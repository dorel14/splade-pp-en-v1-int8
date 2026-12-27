---
license: apache-2.0
language:
  - en
base_model: prithivida/Splade_PP_en_v1
library_name: onnx
pipeline_tag: fill-mask
tags:
  - splade
  - sparse-retrieval
  - learned-sparse-retrieval
  - onnx
  - int8
  - quantized
  - libembedding
---

# Splade_PP_en_v1-int8

INT8 ONNX copy of **SPLADE++ v1** ([prithivida/Splade_PP_en_v1](https://huggingface.co/prithivida/Splade_PP_en_v1)), a sparse retrieval model for English. It runs **about 2.5 times faster on CPU** than the FP32 export, with the same retrieval quality.

It is made for [libembedding-ng](https://github.com/dorel14/libembedding-ng), and works with any ONNX Runtime code that already runs the FP32 export.

## What changed

- **Source:** the FP32 ONNX export [Qdrant/Splade_PP_en_v1](https://huggingface.co/Qdrant/Splade_PP_en_v1), at a pinned revision.
- **Quantization:** the MatMul weights are quantized to INT8, per channel, with dynamic activations (`onnxruntime.quantization.quantize_dynamic`, ONNX Runtime 1.31.0).
- **Unchanged:** the tokenizer and configuration files are copied as they are.
- **Size:** 206 MB instead of 532 MB.
- **Reproducible:** the recipe is at [dorel14/splade-pp-en-v1-int8](https://github.com/dorel14/splade-pp-en-v1-int8), and two builds give a byte-identical file. `build_manifest.json` lists the source revision, the tool versions and the SHA-256 of every file.

## Quality

BEIR SciFact, 300 queries, 1 000 documents (the relevant ones first), 512 tokens:

| | nDCG@10 | Recall@100 | MRR@10 |
|---|---:|---:|---:|
| FP32 | 0.8110 | 0.9660 | 0.7908 |
| **INT8 (this model)** | **0.8136** | **0.9667** | **0.7947** |

The scores are equal within noise. The term weights do change, though (mean cosine 0.997 with FP32): encode documents and queries with the same file, and rebuild an existing index.

## Speed

Documents per second on SciFact abstracts (about 200 words), one text per run:

| CPU | FP32 | INT8 |
|---|---:|---:|
| Intel i7-1065G7, 4 threads | 1.52 | 3.8 |

These figures come from CPUs with VNNI instructions. Without VNNI (AVX2 only), the gain is smaller.

## One text per run

The graph uses `DynamicQuantizeLinear`, so the INT8 scale of each activation is computed over the whole input tensor. In a padded batch, a text's weights would therefore depend on the other texts. **Encode one text per run** if vectors must be reproducible. libembedding-ng does this by itself for such a graph.

## Usage

With libembedding-ng, from a local copy of this repository:

```python
from huggingface_hub import snapshot_download
from libembedding import SparseTextEmbedding

model = SparseTextEmbedding(snapshot_download("dorel14/Splade_PP_en_v1-int8"))
[vector] = model.embed(["What is the capital of France?"])
print(vector.indices[:10], vector.values[:10])
```

With ONNX Runtime directly:

```python
import numpy as np, onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

path = snapshot_download("dorel14/Splade_PP_en_v1-int8")
tok = Tokenizer.from_file(f"{path}/tokenizer.json")
tok.no_padding()
tok.enable_truncation(512)
sess = ort.InferenceSession(f"{path}/model.onnx", providers=["CPUExecutionProvider"])

ids = np.array([tok.encode("What is the capital of France?").ids], dtype=np.int64)
logits = sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids),
                         "token_type_ids": np.zeros_like(ids)})[0][0]
weights = np.log1p(np.maximum(logits, 0)).max(axis=0)   # one weight per vocabulary term
```

## License and credits

Apache-2.0, like the source model. SPLADE++ v1 is by Prithivi Da; the FP32 ONNX export is by Qdrant. See `NOTICE` for what this copy changes.
