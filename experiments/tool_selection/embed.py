"""Encode retrieval inputs with pinned BGE CLS embeddings."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def encode(texts, tokenizer, model, *, device, batch_size, max_length):
    import torch
    output = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            tokens = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(device)
            vectors = model(**tokens).last_hidden_state[:, 0].float()
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
            output[indices] = vectors.cpu().numpy()
            if start % (batch_size * 20) == 0:
                print(f"encoded {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--device", default="cuda", help="PyTorch device (e.g. cuda, cuda:0, or cpu)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.max_length <= 512:
        parser.error("batch size must be positive and max length in [1,512]")
    if args.output.exists() or args.output.with_suffix(".json").exists():
        parser.error("Embedding output already exists, preserve earlier experiment artifacts")
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(42)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA encoding requires a CUDA-capable PyTorch installation and an available GPU, use --device cpu otherwise")
    rows, fingerprints = {}, {}
    for name in ("corpus", "queries"):
        raw = (args.data / f"{name}.jsonl").read_bytes()
        fingerprints[f"{name}.jsonl"] = hashlib.sha256(raw).hexdigest()
        rows[name] = [json.loads(line) for line in raw.splitlines() if line.strip()]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModel.from_pretrained(args.model, revision=args.revision,
                                      use_safetensors=True).to(args.device).eval()
    started = time.monotonic()
    corpus = encode([r["text"] for r in rows["corpus"]], tokenizer, model,
                    device=args.device, batch_size=args.batch_size, max_length=args.max_length)
    queries = encode([QUERY_PREFIX + r["text"] for r in rows["queries"]], tokenizer, model,
                     device=args.device, batch_size=args.batch_size, max_length=args.max_length)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=args.output.parent, suffix=".npz")
    os.close(fd)
    try:
        np.savez(temporary, corpus_ids=np.asarray([r["id"] for r in rows["corpus"]], dtype=str),
                 query_ids=np.asarray([r["id"] for r in rows["queries"]], dtype=str),
                 corpus=corpus, query=queries)
        os.replace(temporary, args.output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    digest = hashlib.sha256()
    with args.output.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    metadata = {"model": args.model, "revision": args.revision, "pooling": "CLS",
                "normalization": "float32 L2", "query_prefix": QUERY_PREFIX,
                "max_length": args.max_length, "batch_size": args.batch_size,
                "data_sha256": fingerprints,
                "embeddings_sha256": digest.hexdigest(),
                "seconds": time.monotonic() - started,
                "versions": {p: importlib.metadata.version(p) for p in
                             ("numpy", "torch", "transformers", "huggingface-hub")}}
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)


if __name__ == "__main__":
    main()
