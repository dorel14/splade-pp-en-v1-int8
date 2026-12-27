# splade-pp-en-v1-int8

Build recipe of [dorel14/Splade_PP_en_v1-int8](https://huggingface.co/dorel14/Splade_PP_en_v1-int8): an INT8 copy of the sparse retrieval model SPLADE++ v1 ([prithivida/Splade_PP_en_v1](https://huggingface.co/prithivida/Splade_PP_en_v1)). It is made for [libembedding-ng](https://github.com/dorel14/libembedding-ng) and works with any ONNX Runtime user.

This repository holds the recipe; Hugging Face holds the files. The 206 MB model is never committed here: GitHub Actions rebuilds it from the pinned FP32 source, checks it, and uploads it.

## What the build does

1. Downloads `model.onnx` and the tokenizer files from [Qdrant/Splade_PP_en_v1](https://huggingface.co/Qdrant/Splade_PP_en_v1), at the revision pinned in `scripts/build.py`.
2. Quantizes the MatMul weights to INT8, per channel, with dynamic activations (`onnxruntime.quantization.quantize_dynamic`). The tools are pinned in `requirements.txt`; two builds give a byte-identical `model.onnx`.
3. Checks the result against FP32 with `scripts/check.py`. On 22 texts encoded one per run, the build fails unless the mean cosine is at least 0.99, the lowest at least 0.97, and the ten heaviest terms overlap by at least 7. It also fails if the graph has no `DynamicQuantizeLinear`.
4. Writes `dist/`: the model, the unchanged tokenizer and config files, the model card (`model_card.md` becomes `README.md`), `LICENSE`, `NOTICE`, `build_manifest.json` (source revision, tool versions, SHA-256 of every file) and `check_report.json`.

## Sync with Hugging Face

`.github/workflows/publish.yml` builds, checks and uploads `dist/` to the Hugging Face repo:

- on a push to `main` that changes the recipe (`scripts/`, `requirements.txt`, `model_card.md`, `LICENSE`, `NOTICE` or the workflow);
- on a `v*` tag;
- by hand (*Actions* → *Build and publish* → *Run workflow*).

It needs one repository secret, **`HF_TOKEN`**: a Hugging Face access token with write access to `dorel14/Splade_PP_en_v1-int8`. Create it at <https://huggingface.co/settings/tokens>, preferably as a fine-grained token limited to that repo, then add it under *Settings* → *Secrets and variables* → *Actions*. Without the secret, the workflow still builds and checks, and uploads nothing.

Edit the model card in `model_card.md` here, not on Hugging Face: the next upload overwrites the Hub copy.

## Build locally (PowerShell)

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/build.py
python scripts/check.py
```

## License

Apache-2.0, like the source model. See `LICENSE` and `NOTICE`.
