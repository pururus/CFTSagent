"""Train linear two-tower projections over frozen cached embeddings.

Run ``python -m experiments.tool_selection.two_tower.train --data DATA --embeddings bge.npz --output RUN``
on CUDA (default) or with ``--device cpu``. Each tower is an independent,
bias-free, identity-initialized square projection. Both training and export L2-normalize
projected vectors: BPR therefore learns dot products on the unit sphere, exactly
matching the exported cosine/dot-product retrieval objective. There is no encoder
finetuning. Every eligible training positive receives one random and one frozen
semantic-hard negative per epoch; ALL annotated positives are excluded before
selecting the full-catalog semantic top 20. Short pools are capped naturally.

Protocol v2 selects the untrained identity (epoch/step zero) or an early learned
checkpoint using validation FullCoverage@10, then Recall@10. Exact ties keep the
identity/first configuration/earliest checkpoint. The conservative three-rate
grid uses at most three epochs, no weight decay or added identity penalty.
Test queries are projected only after selection, never scored here. Pass the
exported projected.npz to the evaluator: query KNN deliberately operates
in the learned, normalized query space, not the original frozen embedding space.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..evaluate import load_data, load_embeddings, top_indices
from ..metrics import selection_metrics


class TwoTower(nn.Module):
    """Project query and endpoint embeddings with separate linear layers.

    The constructor takes the shared embedding ``dimension`` and creates
    the bias-free ``query`` and ``item`` projections with identity weights.
    """

    def __init__(self, dimension: int):
        super().__init__()
        self.query = nn.Linear(dimension, dimension, bias=False)
        self.item = nn.Linear(dimension, dimension, bias=False)
        with torch.no_grad():
            nn.init.eye_(self.query.weight)
            nn.init.eye_(self.item.weight)


def seed_everything(seed: int) -> None:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def project(tower: nn.Module, vectors: np.ndarray, device: torch.device,
            batch_size: int) -> np.ndarray:
    result = np.empty(vectors.shape, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(vectors), batch_size):
            batch = torch.from_numpy(vectors[start:start + batch_size]).to(device)
            output = F.normalize(tower(batch), p=2, dim=1).cpu().numpy()
            norms = np.einsum("ij,ij->i", output, output)
            if not np.isfinite(output).all() or not np.allclose(norms, 1.0, atol=2e-3, rtol=0):
                raise ValueError("Projection produced nonfinite or zero/non-unit vectors")
            result[start:start + len(output)] = output
    return result


def catalog_rankings(queries: np.ndarray, corpus: np.ndarray, ties: np.ndarray,
                     device: torch.device, query_batch_size: int,
                     catalog_batch_size: int, count: int,
                     exclude: list[np.ndarray] | None = None):
    with torch.inference_mode():
        for start in range(0, len(queries), query_batch_size):
            query_batch = torch.from_numpy(queries[start:start + query_batch_size]).to(device)
            best_ids = [np.empty(0, dtype=np.int64) for _ in range(len(query_batch))]
            best_scores = [np.empty(0, dtype=np.float32) for _ in range(len(query_batch))]
            for begin in range(0, len(corpus), catalog_batch_size):
                end = min(begin + catalog_batch_size, len(corpus))
                items = torch.from_numpy(corpus[begin:end]).to(device)
                scores = (query_batch @ items.T).cpu().numpy()
                for row in range(len(query_batch)):
                    if exclude is not None:
                        positives = exclude[start + row]
                        lo, hi = np.searchsorted(positives, (begin, end))
                        scores[row, positives[lo:hi] - begin] = -np.inf
                    local = top_indices(scores[row], min(count, end - begin), ties[begin:end])
                    local = local[np.isfinite(scores[row, local])]
                    ids = np.concatenate((best_ids[row], begin + local))
                    values = np.concatenate((best_scores[row], scores[row, local]))
                    if len(ids):
                        chosen = top_indices(values, min(count, len(ids)), ties[ids])
                        best_ids[row], best_scores[row] = ids[chosen], values[chosen]
            yield start, best_ids


def hard_negative_cache(data, corpus: np.ndarray, queries: np.ndarray,
                        device: torch.device, query_batch_size: int,
                        catalog_batch_size: int):
    train = np.asarray([index for index in data.train
                        if len(data.relevant[int(index)]) < len(corpus)], dtype=np.int64)
    skipped = [data.queries[int(index)]["id"] for index in data.train
               if len(data.relevant[int(index)]) == len(corpus)]
    positives = [np.asarray(sorted(data.relevant[int(index)]), dtype=np.int64) for index in train]
    hard = np.full((len(train), min(20, len(corpus))), -1, dtype=np.int64)
    counts = np.empty(len(train), dtype=np.int64)
    for start, rankings in catalog_rankings(queries[train], corpus, data.corpus_ties,
                                            device, query_batch_size, catalog_batch_size,
                                            20, exclude=positives):
        for offset, ranking in enumerate(rankings):
            hard[start + offset, :len(ranking)] = ranking
            counts[start + offset] = len(ranking)
    return train, positives, hard, counts, skipped


def train_epoch(model: TwoTower, optimizer, corpus: np.ndarray, queries: np.ndarray,
                train: np.ndarray, positives: list[np.ndarray], hard: np.ndarray,
                hard_counts: np.ndarray, example_queries: np.ndarray,
                example_items: np.ndarray, rng: np.random.Generator,
                device: torch.device, batch_size: int, *, step_offset: int,
                validation_steps: int, checkpoint) -> float:
    model.train()
    order = rng.permutation(len(example_queries))
    total = 0.0
    for start in range(0, len(order), batch_size):
        selected = order[start:start + batch_size]
        local_queries = example_queries[selected]
        positive_items = example_items[selected]
        hard_items = hard[local_queries, rng.integers(0, hard_counts[local_queries])]
        random_items = np.empty(len(selected), dtype=np.int64)
        for query in np.unique(local_queries):
            mask = local_queries == query
            annotated = positives[int(query)]
            ranks = rng.integers(0, len(corpus) - len(annotated), size=int(mask.sum()))
            random_items[mask] = ranks + np.searchsorted(
                annotated - np.arange(len(annotated)), ranks, side="right")
        unique_queries, query_inverse = np.unique(train[local_queries], return_inverse=True)
        unique_items, item_inverse = np.unique(
            np.concatenate((positive_items, random_items, hard_items)), return_inverse=True)
        query_vectors = F.normalize(model.query(torch.from_numpy(queries[unique_queries]).to(device)), dim=1)
        item_vectors = F.normalize(model.item(torch.from_numpy(corpus[unique_items]).to(device)), dim=1)
        query_vectors = query_vectors[torch.from_numpy(query_inverse).to(device)]
        indices = torch.from_numpy(item_inverse).to(device).reshape(3, len(selected))
        positive_score = (query_vectors * item_vectors[indices[0]]).sum(dim=1)
        random_score = (query_vectors * item_vectors[indices[1]]).sum(dim=1)
        hard_score = (query_vectors * item_vectors[indices[2]]).sum(dim=1)
        loss = (F.softplus(random_score - positive_score).mean()
                + F.softplus(hard_score - positive_score).mean()) * 0.5
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite BPR loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total += float(loss.detach()) * len(selected)
        step = step_offset + start // batch_size + 1
        if (step in (1, 5, 10, 25) or step % validation_steps == 0
                or start + len(selected) == len(order)):
            checkpoint(step, total / (start + len(selected)),
                       (start + len(selected)) / len(order))
            model.train()
    return total / len(order)


def validation_metrics(model: TwoTower, data, corpus: np.ndarray, queries: np.ndarray,
                       device: torch.device, batch_size: int, query_batch_size: int,
                       catalog_batch_size: int) -> tuple[float, float]:
    model.eval()
    items = project(model.item, corpus, device, batch_size)
    validation_queries = project(model.query, queries[data.validation], device, batch_size)
    totals = np.zeros(2, dtype=np.float64)
    for start, rankings in catalog_rankings(validation_queries, items, data.corpus_ties,
                                            device, query_batch_size, catalog_batch_size, 10):
        for offset, ranking in enumerate(rankings):
            query = int(data.validation[start + offset])
            totals += selection_metrics(ranking, data.relevant[query])
    return tuple(float(value) for value in totals / len(data.validation))


def float_grid(value: str) -> list[float]:
    try:
        values = sorted(set(float(item) for item in value.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated numbers") from error
    if not values or any(not math.isfinite(item) or item < 0 for item in values):
        raise argparse.ArgumentTypeError("Grid entries must be finite and nonnegative")
    return values


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parameter_displacement(model: TwoTower) -> dict[str, float]:
    result = {}
    with torch.no_grad():
        identity = torch.eye(model.query.weight.shape[0], device=model.query.weight.device)
        for name in ("query", "item"):
            distance = float(torch.linalg.vector_norm(getattr(model, name).weight - identity))
            result[f"{name}_identity_frobenius"] = distance
            result[f"{name}_identity_relative"] = distance / math.sqrt(len(identity))
    return result


def load_hard_cache(path: Path, data, corpus: np.ndarray, fingerprint: dict):
    metadata_path = path.with_suffix(".json")
    if not metadata_path.exists():
        metadata_path = path.parent / "projected.json"
    metadata = json.loads(metadata_path.read_text())
    for key in ("data_sha256", "embeddings_sha256"):
        if metadata.get(key) != fingerprint[key]:
            raise ValueError(f"Hard-negative cache {key} differs from source")
    if ("embeddings_sidecar_sha256" in metadata
            and metadata["embeddings_sidecar_sha256"] != fingerprint["embeddings_sidecar_sha256"]):
        raise ValueError("Hard-negative cache embedding sidecar differs from source")
    if "cache_sha256" in metadata and metadata["cache_sha256"] != file_sha256(path):
        raise ValueError("Hard-negative cache checksum differs from metadata")
    train = np.asarray([index for index in data.train
                        if len(data.relevant[int(index)]) < len(corpus)], dtype=np.int64)
    positives = [np.asarray(sorted(data.relevant[int(index)]), dtype=np.int64) for index in train]
    skipped = [data.queries[int(index)]["id"] for index in data.train
               if len(data.relevant[int(index)]) == len(corpus)]
    with np.load(path, allow_pickle=False) as cached:
        expected_queries = np.asarray([data.queries[int(index)]["id"] for index in train], dtype=str)
        expected_corpus = np.asarray([row["id"] for row in data.corpus], dtype=str)
        if (not np.array_equal(cached["query_ids"], expected_queries)
                or not np.array_equal(cached["corpus_ids"], expected_corpus)
                or not np.array_equal(cached["skipped_all_catalog_positive_query_ids"],
                                      np.asarray(skipped, dtype=str))):
            raise ValueError("Hard-negative cache IDs/order differ from prepared data")
        hard, counts = cached["indices"], cached["counts"]
    if (hard.shape != (len(train), min(20, len(corpus))) or counts.shape != (len(train),)
            or hard.dtype.kind not in "iu" or counts.dtype.kind not in "iu"):
        raise ValueError("Hard-negative cache has invalid shape or dtype")
    for row, annotated in enumerate(positives):
        count = int(counts[row])
        eligible = hard[row, :count]
        if (count != min(20, len(corpus) - len(annotated))
                or np.any(eligible < 0) or np.any(eligible >= len(corpus))
                or len(np.unique(eligible)) != count
                or np.intersect1d(eligible, annotated).size
                or np.any(hard[row, count:] != -1)):
            raise ValueError("Hard-negative cache contains invalid/positive entries")
    return train, positives, hard, counts, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output directory")
    parser.add_argument("--device", default="cuda", help="PyTorch device (cuda, cuda:0, or cpu)")
    parser.add_argument("--epochs", type=int, default=3, help="Maximum epochs (1-3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rates", type=float_grid, default=[1e-6, 1e-5, 1e-4])
    parser.add_argument("--weight-decays", type=float_grid, default=[0.0], help="v2 fixes weight decay to zero")
    parser.add_argument("--validation-steps", type=int, default=100,
                        help="Maximum optimizer steps between validation; also steps 1,5,10,25 and epoch ends")
    parser.add_argument("--hard-negative-cache", type=Path,
                        help="Reuse fingerprint-bound hard_negatives.npz")
    parser.add_argument("--batch-size", type=int, default=1024, help="BPR and projection batch size")
    parser.add_argument("--query-batch-size", type=int, default=64, help="Full-catalog scoring query tile")
    parser.add_argument("--catalog-batch-size", type=int, default=4096, help="Full-catalog scoring item tile")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.query_batch_size,
           args.catalog_batch_size, args.validation_steps) < 1:
        parser.error("Epochs, batch sizes and validation steps must be positive")
    if args.epochs > 3 or args.weight_decays != [0.0]:
        parser.error("Protocol v2 permits at most three epochs and fixes weight decay to zero")
    if len(args.learning_rates) > 3 or any(rate > 1e-4 for rate in args.learning_rates):
        parser.error("Protocol v2 permits at most three conservative rates, each <= 1e-4")
    if not 0 <= args.seed < 2 ** 32:
        parser.error("Seed must be in [0, 2**32)")
    if any(rate <= 0 for rate in args.learning_rates):
        parser.error("Learning rates must be strictly positive")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("Training requires --device cpu or a CUDA device")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA training requires a CUDA-capable PyTorch installation and an available GPU, use --device cpu otherwise")
    seed_everything(args.seed)
    data = load_data(args.data)
    sidecar = args.embeddings.with_suffix(".json")
    source_metadata = json.loads(sidecar.read_text())
    if source_metadata.get("data_sha256") != data.fingerprints:
        raise ValueError("Source embedding sidecar fingerprints differ from prepared corpus/queries")
    source_fingerprint = {
        "data_sha256": data.fingerprints,
        "embeddings_sha256": file_sha256(args.embeddings),
        "embeddings_sidecar_sha256": file_sha256(sidecar),
    }
    if ("embeddings_sha256" in source_metadata
            and source_metadata["embeddings_sha256"] != source_fingerprint["embeddings_sha256"]):
        raise ValueError("Source embedding checksum differs from sidecar")
    corpus, queries = load_embeddings(args.embeddings, data)
    if not len(data.validation):
        raise ValueError("Validation queries are required for checkpoint selection")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("Output directory must be empty; never overwrite previous experiment artifacts")
    started = time.monotonic()
    if args.hard_negative_cache is None:
        train, positives, hard, counts, skipped = hard_negative_cache(
            data, corpus, queries, device, args.query_batch_size, args.catalog_batch_size)
    else:
        train, positives, hard, counts, skipped = load_hard_cache(
            args.hard_negative_cache, data, corpus, source_fingerprint)
    np.savez(args.output / "hard_negatives.npz",
             query_ids=np.asarray([data.queries[int(index)]["id"] for index in train], dtype=str),
             corpus_ids=np.asarray([row["id"] for row in data.corpus], dtype=str),
             indices=hard, counts=counts,
             skipped_all_catalog_positive_query_ids=np.asarray(skipped, dtype=str))
    (args.output / "hard_negatives.json").write_text(
        json.dumps({**source_fingerprint, "protocol_version": 2,
                    "cache_sha256": file_sha256(args.output / "hard_negatives.npz")},
                   indent=2) + "\n")
    if not len(train):
        raise ValueError(
            "No train query has an eligible negative, skipped IDs are recorded in hard_negatives.npz")
    example_queries = np.repeat(np.arange(len(train)), [len(items) for items in positives])
    example_items = np.concatenate(positives)
    run_metadata = {
        "protocol_version": 2,
        "model": "twotower",
        "skipped_all_catalog_positive_query_ids": skipped,
        "seed": args.seed,
        "grids": {"learning_rate": args.learning_rates, "weight_decay": args.weight_decays,
                  "epoch": list(range(0, args.epochs + 1))},
        "validation_schedule": {"max_step_interval": args.validation_steps,
                                "early_optimizer_steps": [0, 1, 5, 10, 25],
                                "epoch_end": True},
        **source_fingerprint,
    }
    records = []
    best_score = (-1.0, -1.0)
    best_state = None
    best_record = None

    def record_checkpoint(model, *, trial, rate, decay, epoch, step, loss):
        nonlocal best_score, best_state, best_record
        score = validation_metrics(model, data, corpus, queries, device, args.batch_size,
                                   args.query_batch_size, args.catalog_batch_size)
        record = {"trial": trial, "learning_rate": rate, "weight_decay": decay,
                  "epoch": epoch, "optimizer_step": step,
                  "checkpoint_kind": "untrained_identity" if step == 0 else "learned",
                  "train_bpr_loss": loss, **parameter_displacement(model),
                  "FullCoverage@10": score[0], "Recall@10": score[1], "selected": False}
        if score > best_score:
            if best_record is not None:
                best_record["selected"] = False
            record["selected"] = True
            best_record, best_score = record, score
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        records.append(record)
        (args.output / "search_history.json").write_text(
            json.dumps({**run_metadata, "validation_queries": len(data.validation),
                        "selected": best_record, "records": records}, indent=2) + "\n")
        print(json.dumps(record), flush=True)

    identity = TwoTower(corpus.shape[1]).to(device)
    record_checkpoint(identity, trial=None, rate=None, decay=None, epoch=0, step=0, loss=None)
    del identity
    steps_per_epoch = math.ceil(len(example_items) / args.batch_size)
    for trial, (rate, decay) in enumerate(itertools.product(args.learning_rates, args.weight_decays)):
        seed_everything(args.seed)
        rng = np.random.default_rng(args.seed)
        model = TwoTower(corpus.shape[1]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
        for epoch in range(1, args.epochs + 1):
            def checkpoint(step, loss, fraction):
                record_checkpoint(model, trial=trial, rate=rate, decay=decay,
                                  epoch=epoch - 1 + fraction, step=step, loss=loss)

            train_epoch(model, optimizer, corpus, queries, train, positives,
                        hard, counts, example_queries, example_items, rng, device, args.batch_size,
                        step_offset=(epoch - 1) * steps_per_epoch,
                        validation_steps=args.validation_steps, checkpoint=checkpoint)
        del optimizer, model
    model = TwoTower(corpus.shape[1]).to(device)
    model.load_state_dict(best_state)
    model.eval()
    checkpoint = {**run_metadata, "state_dict": best_state, "dimension": corpus.shape[1],
                  "selected": best_record}
    torch.save(checkpoint, args.output / "checkpoint.pt")
    projected_items = project(model.item, corpus, device, args.batch_size)
    projected_queries = project(model.query, queries, device, args.batch_size)
    np.savez(args.output / "projected.npz",
             corpus_ids=np.asarray([row["id"] for row in data.corpus], dtype=str),
             query_ids=np.asarray([row["id"] for row in data.queries], dtype=str),
             corpus=projected_items, query=projected_queries)
    metadata = {**run_metadata, "selected": best_record, "torch_version": torch.__version__,
                "numpy_version": np.__version__, "seconds": time.monotonic() - started,
                "training_queries": len(train), "training_positive_pairs": len(example_items),
                "batch_size": args.batch_size, "query_batch_size": args.query_batch_size,
                "catalog_batch_size": args.catalog_batch_size, "normalized_float32": True,
                "checkpoint": "checkpoint.pt"}
    (args.output / "projected.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"selected": best_record}), flush=True)


if __name__ == "__main__":
    main()
