"""Precompute and verify BGE CLS embeddings for all datasets and API description formats."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from experiments.tool_selection.core.data_io import (
    API_FORMATS,
    DATASETS,
    DatasetLocation,
    QUERY_INSTRUCTION,
    data_with_catalogues,
    load_experiment_inputs,
)


def location_slug(location: DatasetLocation) -> str:
    return location.name.replace(" ", "-")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".json")
    os.close(fd)
    try:
        Path(tmp).write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_savez(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def encode_texts(texts: list[str], tokenizer, model, *, device: str, batch_size: int, max_length: int) -> np.ndarray:
    """Encode texts with BGE CLS pooling + float32 L2 normalization (matches BGE-v1.5 contract)."""
    import torch

    if not texts:
        return np.empty((0, model.config.hidden_size), dtype=np.float32)
    output = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            tokens = tokenizer(
                [texts[i] for i in indices],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            hidden = model(**tokens).last_hidden_state[:, 0].float()
            vectors = torch.nn.functional.normalize(hidden, p=2, dim=1)
            output[indices] = vectors.cpu().numpy()
            if start % (batch_size * 40) == 0:
                print(f"  encoded {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    norms = np.einsum("ij,ij->i", output, output)
    if not np.isfinite(output).all() or not np.allclose(norms, 1.0, atol=2e-3, rtol=0):
        raise ValueError("Encoder produced non-finite or non-unit vectors")
    return output


def load_cached_queries(cache_dir: Path, location: DatasetLocation) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    path = cache_dir / "queries" / f"{location_slug(location)}.npz"
    with np.load(path, allow_pickle=False) as archive:
        ids = {}
        vecs = {}
        for key in archive.files:
            if key.endswith("_ids"):
                split = key[:-4]
                ids[split] = archive[key].astype(np.int64)
                vecs[split] = archive[f"{split}_vecs"].astype(np.float32)
    return ids, vecs


def load_cached_corpus(cache_dir: Path, api_format: str, location: DatasetLocation) -> tuple[np.ndarray, np.ndarray]:
    path = cache_dir / "corpus" / api_format / f"{location_slug(location)}.npz"
    with np.load(path, allow_pickle=False) as archive:
        return archive["api_ids"].astype(np.int64), archive["vecs"].astype(np.float32)


def precompute_embeddings(
    repo_root: Path,
    weights: Path,
    output_dir: Path,
    *,
    encoder_name: str,
    device: str = "cuda",
    batch_size: int = 128,
    max_length: int = 512,
    api_formats: tuple[str, ...] = API_FORMATS,
) -> dict:
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not weights.is_dir():
        raise FileNotFoundError(f"Local BGE weights directory not found: {weights}")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    torch.manual_seed(67)
    started = time.monotonic()
    prepared, provenance = load_experiment_inputs(repo_root)

    print(f"[{encoder_name}] Loading tokenizer & model from {weights} on {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(weights), local_files_only=True)
    model = AutoModel.from_pretrained(str(weights), local_files_only=True).to(device).eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    query_manifest = {}
    for location in DATASETS:
        slug = location_slug(location)
        out_path = output_dir / "queries" / f"{slug}.npz"
        meta_path = out_path.with_suffix(".json")
        expected_hash = provenance["full"][location]["hashes"]["requests.parquet"]
        if out_path.is_file() and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("requests_sha256") == expected_hash and meta.get("encoder_name") == encoder_name:
                print(f"[{encoder_name}] Reusing cached queries: {slug}", flush=True)
                query_manifest[slug] = meta
                continue
        data = prepared[location]
        arrays = {}
        counts = {}
        print(f"[{encoder_name}] Encoding queries for {location.name}", flush=True)
        for split in sorted(data.queries):
            ids = np.asarray(sorted(data.queries[split]), dtype=np.int64)
            texts = [QUERY_INSTRUCTION + data.queries[split][int(i)] for i in ids]
            vecs = encode_texts(texts, tokenizer, model, device=device, batch_size=batch_size, max_length=max_length)
            arrays[f"{split}_ids"] = ids
            arrays[f"{split}_vecs"] = vecs
            counts[split] = int(len(ids))
        atomic_savez(out_path, **arrays)
        meta = {
            "encoder_name": encoder_name,
            "weights": str(weights),
            "location": location.name,
            "query_instruction": QUERY_INSTRUCTION,
            "max_length": max_length,
            "pooling": "CLS",
            "normalization": "float32_l2",
            "counts": counts,
            "requests_sha256": expected_hash,
            "npz_sha256": file_sha256(out_path),
        }
        atomic_write_json(meta_path, meta)
        query_manifest[slug] = meta

    corpus_manifest = {}
    for api_format in api_formats:
        corpus_manifest[api_format] = {}
        datasets = data_with_catalogues(prepared, provenance[api_format], api_format)
        for location in DATASETS:
            slug = location_slug(location)
            out_path = output_dir / "corpus" / api_format / f"{slug}.npz"
            meta_path = out_path.with_suffix(".json")
            expected_hash = provenance[api_format][location]["hashes"]["apis.parquet"]
            if out_path.is_file() and meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("apis_sha256") == expected_hash and meta.get("encoder_name") == encoder_name:
                    print(f"[{encoder_name}] Reusing cached corpus: {api_format}/{slug}", flush=True)
                    corpus_manifest[api_format][slug] = meta
                    continue
            data = datasets[location]
            api_ids = np.asarray(sorted(data.corpus), dtype=np.int64)
            texts = [data.corpus[int(i)]["description"] for i in api_ids]
            print(f"[{encoder_name}] Encoding corpus {api_format}/{location.name} ({len(api_ids)} APIs)", flush=True)
            vecs = encode_texts(texts, tokenizer, model, device=device, batch_size=batch_size, max_length=max_length)
            atomic_savez(out_path, api_ids=api_ids, vecs=vecs)
            meta = {
                "encoder_name": encoder_name,
                "weights": str(weights),
                "api_format": api_format,
                "location": location.name,
                "max_length": max_length,
                "pooling": "CLS",
                "normalization": "float32_l2",
                "count": int(len(api_ids)),
                "apis_sha256": expected_hash,
                "npz_sha256": file_sha256(out_path),
            }
            atomic_write_json(meta_path, meta)
            corpus_manifest[api_format][slug] = meta

    manifest = {
        "encoder_name": encoder_name,
        "weights": str(weights),
        "dimension": int(model.config.hidden_size),
        "query_instruction": QUERY_INSTRUCTION,
        "max_length": max_length,
        "device": device,
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "elapsed_s": time.monotonic() - started,
        "queries": query_manifest,
        "corpus": corpus_manifest,
    }
    atomic_write_json(output_dir / "manifest.json", manifest)
    print(f"[{encoder_name}] Done in {manifest['elapsed_s']:.1f}s -> {output_dir}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--encoder-name", required=True, choices=("bge-small", "bge-base"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()
    precompute_embeddings(
        args.repo_root,
        args.weights,
        args.output_dir,
        encoder_name=args.encoder_name,
        device=args.device,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
