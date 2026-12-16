"""Two-Tower linear projections over frozen BGE embeddings with 3 training regimes.

Implements the three objectives from experiments/model_suite.py:
  - MSE: weighted squared error over full train-catalog interaction matrix
  - BPR/random: pairwise BPR with uniformly sampled train-catalog negatives
  - BPR/semantic: pairwise BPR with frozen-BGE semantic hard negatives (top-H)

Each tower is a bias-free, identity-initialized square projection followed by
L2 normalization, supporting MSE and BPR training regimes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import os
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.evaluation import CUTOFFS, metric_matrix

TWO_TOWER_MODES = ("MSE", "BPR/random", "BPR/semantic")


class TwoTower(nn.Module):
    """Independent bias-free square projections for queries and APIs."""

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
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def project_vectors(tower: nn.Module, vectors: np.ndarray, device: torch.device, batch_size: int = 1024) -> np.ndarray:
    result = np.empty(vectors.shape, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(vectors), batch_size):
            batch = torch.from_numpy(vectors[start:start + batch_size]).to(device)
            out = F.normalize(tower(batch), p=2, dim=1).cpu().numpy()
            norms = np.einsum("ij,ij->i", out, out)
            if not np.isfinite(out).all() or not np.allclose(norms, 1.0, atol=2e-3, rtol=0):
                raise ValueError("Two-Tower projection produced non-finite or non-unit vectors")
            result[start:start + len(out)] = out
    return result


def topk_from_scores(scores: np.ndarray, candidate_ids: np.ndarray, k: int = 20) -> list[list[int]]:
    """Return deterministic top-k candidate IDs, breaking ties by ascending ID."""
    k = min(k, scores.shape[1])
    rankings: list[list[int]] = []
    n_items = scores.shape[1]
    for row in scores:
        if k == n_items:
            order = np.lexsort((candidate_ids, -row))
        else:
            threshold = np.partition(row, n_items - k)[n_items - k]
            above = np.flatnonzero(row > threshold)
            equal = np.flatnonzero(row == threshold)
            needed = k - len(above)
            if needed < len(equal):
                chosen = np.argpartition(candidate_ids[equal], needed - 1)[:needed]
                equal = equal[chosen]
            pool = np.concatenate((above, equal))
            order = pool[np.lexsort((candidate_ids[pool], -row[pool]))]
        rankings.append(candidate_ids[order].tolist())
    return rankings


def _build_hard_negatives(
    train_query_vecs: np.ndarray,
    train_item_vecs: np.ndarray,
    positives: list[np.ndarray],
    hard_pool_size: int,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Top-H most similar non-positive train APIs per query (frozen semantic hard negatives)."""
    n_queries = len(train_query_vecs)
    n_items = len(train_item_vecs)
    pool_width = min(hard_pool_size, n_items)
    hard = np.full((n_queries, pool_width), -1, dtype=np.int64)
    counts = np.zeros(n_queries, dtype=np.int64)
    items_t = torch.from_numpy(train_item_vecs).to(device)
    with torch.inference_mode():
        for start in range(0, n_queries, batch_size):
            end = min(start + batch_size, n_queries)
            q_t = torch.from_numpy(train_query_vecs[start:end]).to(device)
            scores = (q_t @ items_t.T).cpu().numpy()
            for offset in range(end - start):
                row_idx = start + offset
                pos = positives[row_idx]
                row_scores = scores[offset]
                if len(pos):
                    row_scores[pos] = -np.inf
                avail = n_items - len(pos)
                take = min(pool_width, avail)
                if take <= 0:
                    continue
                if take == n_items:
                    order = np.argsort(-row_scores, kind="stable")[:take]
                else:
                    idx = np.argpartition(-row_scores, take - 1)[:take]
                    order = idx[np.argsort(-row_scores[idx], kind="stable")]
                hard[row_idx, :take] = order
                counts[row_idx] = take
    return hard, counts


def _eval_validation(
    model: TwoTower,
    val_query_vecs: np.ndarray,
    val_corpus_vecs: np.ndarray,
    val_corpus_ids: np.ndarray,
    val_labels: list[set[int]],
    device: torch.device,
    batch_size: int = 512,
) -> tuple[float, float, float]:
    """Return (FullCoverage@10, Recall@10, NDCG@10) on active validation queries."""
    model.eval()
    q_proj = project_vectors(model.query, val_query_vecs, device, batch_size=1024)
    i_proj = project_vectors(model.item, val_corpus_vecs, device, batch_size=1024)
    i_t = torch.from_numpy(i_proj).to(device)
    rankings: list[list[int]] = []
    with torch.inference_mode():
        for start in range(0, len(q_proj), batch_size):
            q_t = torch.from_numpy(q_proj[start:start + batch_size]).to(device)
            scores = (q_t @ i_t.T).cpu().numpy()
            rankings.extend(topk_from_scores(scores, val_corpus_ids, k=max(CUTOFFS)))
    values = metric_matrix(rankings, val_labels, kmax=max(CUTOFFS))[:, :, 9]  # K=10 -> index 9
    means = values.mean(axis=0)  # (Recall@10, NDCG@10, FullCoverage@10)
    return float(means[2]), float(means[0]), float(means[1])


@dataclass
class TwoTowerModeResult:
    mode: str
    state_dict: dict[str, torch.Tensor]
    best_record: dict
    history: list[dict]
    fit_s: float


def train_two_tower_mode(
    *,
    mode: str,
    train_query_vecs: np.ndarray,
    train_item_vecs: np.ndarray,
    train_positives: list[np.ndarray],
    val_query_vecs: np.ndarray,
    val_corpus_vecs: np.ndarray,
    val_corpus_ids: np.ndarray,
    val_labels: list[set[int]],
    device: torch.device,
    seed: int = 67,
    epochs: int = 5,
    learning_rates: tuple[float, ...] = (1e-5, 1e-4, 1e-3),
    positive_weights: tuple[float, ...] = (1.0, 5.0),
    negatives_per_positive_grid: tuple[int, ...] = (1, 3),
    hard_pool_size: int = 20,
    mse_batch_size: int = 256,
    bpr_batch_size: int = 1024,
    validation_steps: int = 100,
) -> TwoTowerModeResult:
    """Tune and train Two-Tower in one regime (MSE, BPR/random, or BPR/semantic)."""
    if mode not in TWO_TOWER_MODES:
        raise ValueError(f"Unsupported Two-Tower mode: {mode}")

    started = perf_counter()
    dim = train_item_vecs.shape[1]
    n_items = train_item_vecs.shape[0]

    # Filter queries eligible for training (at least 1 positive and at least 1 negative in train_corpus).
    eligible_q = np.asarray(
        [i for i, pos in enumerate(train_positives) if 0 < len(pos) < n_items],
        dtype=np.int64,
    )
    if not len(eligible_q):
        raise ValueError(f"No eligible training queries for Two-Tower ({mode})")
    eligible_pos = [train_positives[int(i)] for i in eligible_q]

    hard_cache = None
    hard_counts = None
    if mode == "BPR/semantic":
        hard_cache, hard_counts = _build_hard_negatives(
            train_query_vecs[eligible_q],
            train_item_vecs,
            eligible_pos,
            hard_pool_size=hard_pool_size,
            device=device,
        )

    # Pre-stage tensors on GPU (train matrices are small: <= 19k x 768 ~= 58MB).
    q_all_t = torch.from_numpy(train_query_vecs).to(device)
    i_all_t = torch.from_numpy(train_item_vecs).to(device)

    history: list[dict] = []
    best_score = (-1.0, -1.0, -1.0)
    best_state = None
    best_record = None

    def record_ckpt(model: TwoTower, *, trial_idx, config: dict, epoch: float, step: int, train_loss):
        nonlocal best_score, best_state, best_record
        fc10, r10, ndcg10 = _eval_validation(
            model, val_query_vecs, val_corpus_vecs, val_corpus_ids, val_labels, device
        )
        score = (fc10, r10, ndcg10)
        rec = {
            "mode": mode,
            "trial": trial_idx,
            **config,
            "epoch": round(float(epoch), 4),
            "optimizer_step": int(step),
            "checkpoint_kind": "untrained_identity" if step == 0 else "learned",
            "train_loss": None if train_loss is None else float(train_loss),
            "FullCoverage@10": fc10,
            "Recall@10": r10,
            "NDCG@10": ndcg10,
            "selected": False,
        }
        if score > best_score:
            if best_record is not None:
                best_record["selected"] = False
            rec["selected"] = True
            best_record = rec
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(rec)

    # Evaluate identity initialization (epoch 0) as the untrained baseline.
    seed_everything(seed)
    identity = TwoTower(dim).to(device)
    record_ckpt(
        identity,
        trial_idx=None,
        config={"learning_rate": None, "positive_weight": None, "negatives_per_positive": None},
        epoch=0.0,
        step=0,
        train_loss=None,
    )
    del identity

    if mode == "MSE":
        grid = [
            {"learning_rate": lr, "positive_weight": pw, "negatives_per_positive": None}
            for lr in learning_rates
            for pw in positive_weights
        ]
        # Build dense binary target matrix only per batch to keep memory tiny.
        for trial_idx, cfg in enumerate(grid):
            seed_everything(seed)
            rng = np.random.default_rng(seed)
            model = TwoTower(dim).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.0)
            pw = float(cfg["positive_weight"])
            steps_per_epoch = math.ceil(len(eligible_q) / mse_batch_size)
            for ep in range(1, epochs + 1):
                model.train()
                order = rng.permutation(len(eligible_q))
                total_loss = 0.0
                seen = 0
                for start in range(0, len(order), mse_batch_size):
                    sel = order[start:start + mse_batch_size]
                    q_ids = eligible_q[sel]
                    q_idx_t = torch.from_numpy(q_ids).to(device)
                    q_vec = F.normalize(model.query(q_all_t[q_idx_t]), p=2, dim=1)
                    i_vec = F.normalize(model.item(i_all_t), p=2, dim=1)
                    preds = q_vec @ i_vec.T
                    truth = np.zeros((len(sel), n_items), dtype=np.float32)
                    for row_i, local_i in enumerate(sel):
                        truth[row_i, eligible_pos[int(local_i)]] = 1.0
                    truth_t = torch.from_numpy(truth).to(device)
                    weights_t = torch.where(truth_t > 0, pw, 1.0)
                    loss = (weights_t * (preds - truth_t).square()).mean()
                    if not torch.isfinite(loss):
                        raise ValueError("Non-finite Two-Tower MSE loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(sel)
                    seen += len(sel)
                    step = (ep - 1) * steps_per_epoch + start // mse_batch_size + 1
                    if step in (1, 5, 10, 25) or step % validation_steps == 0 or seen == len(order):
                        record_ckpt(
                            model,
                            trial_idx=trial_idx,
                            config=cfg,
                            epoch=(ep - 1) + seen / len(order),
                            step=step,
                            train_loss=total_loss / seen,
                        )
                        model.train()
            del optimizer, model
    else:
        # BPR/random or BPR/semantic
        ex_q_base = np.repeat(np.arange(len(eligible_q), dtype=np.int64), [len(p) for p in eligible_pos])
        ex_i_base = np.concatenate(eligible_pos)
        grid = [
            {
                "learning_rate": lr,
                "positive_weight": None,
                "negatives_per_positive": npp,
                **({"hard_pool_size": hard_pool_size} if mode == "BPR/semantic" else {}),
            }
            for lr in learning_rates
            for npp in negatives_per_positive_grid
        ]
        for trial_idx, cfg in enumerate(grid):
            seed_everything(seed)
            rng = np.random.default_rng(seed)
            model = TwoTower(dim).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=0.0)
            npp = int(cfg["negatives_per_positive"])
            ex_q = np.repeat(ex_q_base, npp)
            ex_i = np.repeat(ex_i_base, npp)
            steps_per_epoch = math.ceil(len(ex_q) / bpr_batch_size)
            for ep in range(1, epochs + 1):
                model.train()
                order = rng.permutation(len(ex_q))
                total_loss = 0.0
                seen = 0
                for start in range(0, len(order), bpr_batch_size):
                    sel = order[start:start + bpr_batch_size]
                    local_q = ex_q[sel]
                    pos_items = ex_i[sel]
                    if mode == "BPR/semantic":
                        neg_items = hard_cache[local_q, rng.integers(0, hard_counts[local_q])]
                    else:
                        neg_items = np.empty(len(sel), dtype=np.int64)
                        for q_local in np.unique(local_q):
                            mask = local_q == q_local
                            annotated = eligible_pos[int(q_local)]
                            ranks = rng.integers(0, n_items - len(annotated), size=int(mask.sum()))
                            neg_items[mask] = ranks + np.searchsorted(
                                annotated - np.arange(len(annotated)), ranks, side="right"
                            )
                    uniq_q, q_inv = np.unique(eligible_q[local_q], return_inverse=True)
                    uniq_i, i_inv = np.unique(np.concatenate((pos_items, neg_items)), return_inverse=True)
                    q_proj = F.normalize(model.query(q_all_t[torch.from_numpy(uniq_q).to(device)]), p=2, dim=1)
                    i_proj = F.normalize(model.item(i_all_t[torch.from_numpy(uniq_i).to(device)]), p=2, dim=1)
                    q_vec = q_proj[torch.from_numpy(q_inv).to(device)]
                    i_idx = torch.from_numpy(i_inv).to(device).reshape(2, len(sel))
                    pos_score = (q_vec * i_proj[i_idx[0]]).sum(dim=1)
                    neg_score = (q_vec * i_proj[i_idx[1]]).sum(dim=1)
                    loss = F.softplus(neg_score - pos_score).mean()
                    if not torch.isfinite(loss):
                        raise ValueError(f"Non-finite Two-Tower {mode} loss")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total_loss += float(loss.detach()) * len(sel)
                    seen += len(sel)
                    step = (ep - 1) * steps_per_epoch + start // bpr_batch_size + 1
                    if step in (1, 5, 10, 25) or step % validation_steps == 0 or seen == len(order):
                        record_ckpt(
                            model,
                            trial_idx=trial_idx,
                            config=cfg,
                            epoch=(ep - 1) + seen / len(order),
                            step=step,
                            train_loss=total_loss / seen,
                        )
                        model.train()
            del optimizer, model

    fit_s = perf_counter() - started
    print(
        f"  Two-Tower ({mode}) best: FC@10={best_record['FullCoverage@10']:.4f} "
        f"R@10={best_record['Recall@10']:.4f} NDCG@10={best_record['NDCG@10']:.4f} "
        f"lr={best_record['learning_rate']} ep={best_record['epoch']} ({fit_s:.1f}s)",
        flush=True,
    )
    return TwoTowerModeResult(
        mode=mode,
        state_dict=best_state,
        best_record=best_record,
        history=history,
        fit_s=fit_s,
    )
