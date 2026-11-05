"""Cross-modal alignment: learn projection ``W`` from the structure space of the
knowledge graph into the text space of defect-report queries.

The paper (§4.3.2) aligns the two modalities with a learnable linear map ``W``:
report query vectors ``q_i`` come from Word2Vec (text space) and knowledge-graph
triple vectors ``t_j`` come from TransH (structure space).  ``W`` is trained with
the InfoNCE contrastive objective

    L_i = -log( exp(s_i^+ / tau) / ( exp(s_i^+ / tau) + sum_k exp(s_i^-_k / tau) ) ),
    s = cos(q_i, W t_j)

where for report ``i`` the positive ``t^+`` is the triple vector of its true
fix (a triple whose head or tail is the ground-truth method) and the negatives
``t^-_k`` are triple vectors of unrelated methods.  After training ``W`` is
frozen and consumed by :mod:`localizer` through :meth:`CrossModalAligner.project`.

Notes
-----
* Everything is seeded (``torch.manual_seed`` plus a seeded generator) so runs
  are reproducible.
* The softmax is evaluated with :func:`torch.log_softmax` (log-sum-exp) rather
  than an explicit ``exp``/``log`` ratio, which keeps ``-log(softmax)[0]``
  numerically stable when ``tau`` is small.
* ``project`` runs under :func:`torch.no_grad` and returns float32 NumPy.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config, effective_dim_text

__all__ = ["CrossModalAligner", "segment_mean", "train_alignment"]

_EPS = 1e-12


def segment_mean(values: torch.Tensor, owner: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Mean of ``values`` grouped by ``owner``, as a ``(n_rows,)`` tensor.

    ``values`` is 1-D and ``owner[j]`` is the row that element ``j`` belongs to.
    Rows no element maps to come out as ``0`` (never ``NaN``).

    A ragged per-report mean expressed this way is O(total elements) memory,
    whereas materialising a padded ``(n_rows, max_group, ...)`` tensor costs
    ``n_rows * max_group`` and explodes when one report owns far more positives
    than the rest (SWT: one report owns 9761 of 415492 positives, so padding to
    ``(3752, 9761, 300)`` needs ~44 GB and aborts the run).
    """
    if values.numel() == 0:
        return torch.zeros(n_rows, dtype=values.dtype, device=values.device)
    total = torch.zeros(n_rows, dtype=values.dtype, device=values.device)
    count = torch.zeros(n_rows, dtype=values.dtype, device=values.device)
    total.index_add_(0, owner, values)
    count.index_add_(0, owner, torch.ones_like(values))
    return total / count.clamp_min(1.0)

#: Reports handled at once when gathering their negatives.  The negatives form a
#: dense ``(n_reports, k)`` index block exactly when every report draws ``k`` of
#: them; ``k`` is ``cfg.align_neg`` for every report (``_sample_negatives`` only
#: shrinks it when a report has fewer than ``k`` available triples), so the block
#: is built at most once per report and reused across the 100 epochs.
_NEG_BLOCK = 4096

#: Largest element count of a square score tile ``(n_reports, n_reports)`` built
#: for one contrastive block.  ``4096**2`` floats is 64 MB -- cache-resident, and
#: the backward pass through it stays in the same tile, unlike the 84 M-element
#: ``(n_triples, d)`` gradient that made the old per-report loop pathologically
#: slow to differentiate.
_MAX_TILE = 4096 ** 2


def _negative_block(neg_idx, k: int | None):
    """Return ``(neg_rows, block_size)`` for the negatives, or ``(None, 0)``.

    ``neg_rows`` is a ``(n_reports, k)`` int64 tensor of negative triple indices
    and ``block_size`` the number of reports per contrastive block.  When the
    negatives are ragged (any report drew fewer than ``k``) this returns
    ``(None, 0)`` and the caller falls back to the per-report path.
    """
    n_reports = len(neg_idx)
    if not n_reports:
        return None, 0
    lengths = [int(np.asarray(n).reshape(-1).size) for n in neg_idx]
    if k is None or k <= 0 or any(length != k for length in lengths):
        return None, 0
    rows = np.empty((n_reports, k), dtype="int64")
    for i, n in enumerate(neg_idx):
        rows[i] = np.asarray(n, dtype="int64").reshape(-1)
    if int(rows.min()) < 0:
        return None, 0
    block = max(1, min(_NEG_BLOCK, _MAX_TILE // max(1, k)))
    return torch.as_tensor(rows, dtype=torch.long), block


class CrossModalAligner:
    """Learn ``W: R^dim_kg -> R^dim_text`` with the InfoNCE contrastive loss.

    Parameters
    ----------
    dim_kg:
        Dimensionality of the knowledge-graph (structure) triple vectors.
    dim_text:
        Dimensionality of the Word2Vec (text) query vectors.
    tau:
        InfoNCE temperature.
    lr:
        Adam learning rate.
    epochs:
        Number of full passes over the reports in :meth:`fit`.
    neg:
        Number of negatives kept per report.  Only used as a fallback when
        :meth:`fit` is called without explicit ``neg_idx``; when explicit
        negatives are supplied they are all used.
    seed:
        Seed for parameter initialisation (and torch's global RNG).
    device:
        Torch device string; defaults to ``"cpu"`` (the installed torch is a
        CPU build — no CUDA wheel is required).
    """

    def __init__(
        self,
        dim_kg: int,
        dim_text: int,
        tau: float,
        lr: float,
        epochs: int,
        neg: int,
        seed: int,
        device: str = "cpu",
    ) -> None:
        self.dim_kg = int(dim_kg)
        self.dim_text = int(dim_text)
        self.tau = float(tau)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.neg = int(neg)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.W = nn.Linear(self.dim_kg, self.dim_text, bias=False).to(self.device)

    # -- training ----------------------------------------------------------
    def fit(
        self,
        query_vecs: np.ndarray,
        pos_idx: list[np.ndarray],
        neg_idx: list[np.ndarray],
        triple_vecs: np.ndarray,
    ) -> list[float]:
        """Train ``W`` with InfoNCE; return the per-epoch mean loss.

        Parameters
        ----------
        query_vecs:
            ``(n_reports, dim_text)`` text-space query vectors.
        pos_idx:
            Length-``n_reports`` list; ``pos_idx[i]`` holds the triple indices
            that are positives for report ``i``.
        neg_idx:
            Length-``n_reports`` list; ``neg_idx[i]`` holds the triple indices
            that are negatives for report ``i``.
        triple_vecs:
            ``(n_triples, dim_kg)`` structure-space triple vectors.
        """
        q = torch.as_tensor(np.asarray(query_vecs), dtype=torch.float32,
                            device=self.device).reshape(len(pos_idx), self.dim_text)
        t = torch.as_tensor(np.asarray(triple_vecs), dtype=torch.float32,
                            device=self.device).reshape(-1, self.dim_kg)

        n_reports = q.shape[0]
        if not (len(pos_idx) == len(neg_idx) == n_reports):
            raise ValueError(
                "query_vecs, pos_idx and neg_idx must agree on the number of "
                f"reports, got {n_reports}, {len(pos_idx)}, {len(neg_idx)}"
            )
        if n_reports == 0:
            return []

        # Positives vary wildly in count per report (SWT: 1 to 9761).  Store them
        # flat -- a concatenated index vector plus a per-element owner row -- and
        # average with ``index_add_``.  The padding alternative materialises
        # (n_reports, max_pos, dim) and needs tens of GB at dataset scale.
        lengths = np.asarray([len(p) for p in pos_idx], dtype="int64")
        if n_reports and int(lengths.min()) < 1:
            raise ValueError("each report needs at least one positive index")
        pos_flat = np.concatenate(
            [np.asarray(p, dtype="int64").reshape(-1) for p in pos_idx]
        ) if n_reports else np.zeros(0, dtype="int64")
        owner_np = np.repeat(
            np.arange(n_reports, dtype="int64"), lengths
        ) if n_reports else np.zeros(0, dtype="int64")
        pos_flat_t = torch.as_tensor(pos_flat, dtype=torch.long, device=self.device)
        pos_owner = torch.as_tensor(owner_np, dtype=torch.long, device=self.device)

        # Negatives as one dense (n_reports, k) block, prepared once and moved to
        # the device once instead of re-materialising it in every one of the 100
        # epochs (see ``_negative_block`` for the ragged fallback).
        neg_rows, block = _negative_block(neg_idx, self.neg)
        if neg_rows is not None:
            neg_rows = neg_rows.to(self.device)

        optimizer = torch.optim.Adam(self.W.parameters(), lr=self.lr)
        losses: list[float] = []

        for _ in range(self.epochs):
            optimizer.zero_grad()
            loss = self._epoch_loss(q, pos_flat_t, pos_owner, neg_idx, t,
                                    neg_rows, block)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        return losses

    def _epoch_loss(
        self,
        q: torch.Tensor,
        pos_flat: torch.Tensor,
        pos_owner: torch.Tensor,
        neg_idx: list[np.ndarray],
        t: torch.Tensor,
        neg_rows: torch.Tensor | None = None,
        block: int = 0,
    ) -> torch.Tensor:
        """Mean InfoNCE loss over the reports for one epoch."""
        qn = F.normalize(q, dim=-1, eps=_EPS)                  # (n_reports, d_text)
        proj = F.normalize(self.W(t), dim=-1, eps=_EPS)        # (n_triples, d_text)

        # Positive logit per report: mean cosine over its positive triples.
        # ``pos_flat`` is the concatenation of every report's positives and
        # ``pos_owner`` maps each element to its report; no ragged padding.
        pos_sims = (proj[pos_flat] * qn[pos_owner]).sum(dim=-1)  # (total_pos,)
        s_pos = segment_mean(pos_sims, pos_owner, q.shape[0])    # (n_reports,)

        if neg_rows is not None and block > 0:
            return self._blocked_loss(qn, proj, s_pos, neg_rows, block)

        total = q.shape[0]
        losses = []
        for i in range(total):
            negs = np.asarray(neg_idx[i], dtype="int64").reshape(-1)
            if negs.size == 0:
                raise ValueError(f"report {i} has no negative indices")
            neg_rows_i = torch.as_tensor(negs, dtype=torch.long, device=q.device)
            s_neg = (proj[neg_rows_i] * qn[i]).sum(dim=-1)     # (n_neg,)
            logits = torch.cat([s_pos[i].reshape(1), s_neg]) / self.tau
            losses.append(-F.log_softmax(logits, dim=0)[0])
        return torch.stack(losses).mean()

    def _blocked_loss(
        self,
        qn: torch.Tensor,
        proj: torch.Tensor,
        s_pos: torch.Tensor,
        neg_rows: torch.Tensor,
        block: int,
    ) -> torch.Tensor:
        """InfoNCE for dense negatives, ``block`` reports at a time.

        For reports ``i`` in a block, ``neg_rows[i]`` are its ``k`` negatives, so
        its logits are ``[s_pos[i], cos(q_i, proj[neg_rows[i]])]``.  Doing this for
        the whole block as one ``(b, k)`` gather replaces ``b`` separate backward
        graphs, and because the block's score tile is small the gradient reaching
        ``proj`` stays local instead of being recomputed against the full
        ``(n_triples, d)`` matrix ``n_reports`` times.
        """
        n_neg = neg_rows.shape[1]
        terms = []
        for start in range(0, qn.shape[0], block):
            stop = min(start + block, qn.shape[0])
            s_neg = (proj[neg_rows[start:stop]] * qn[start:stop].unsqueeze(1)).sum(-1)
            logits = torch.cat(
                [s_pos[start:stop].reshape(-1, 1), s_neg], dim=1
            ) / self.tau                                            # (b, 1 + k)
            terms.append(-F.log_softmax(logits, dim=1)[:, 0])
        return torch.cat(terms).mean()

    # -- inference ---------------------------------------------------------
    def project(self, triple_vecs: np.ndarray) -> np.ndarray:
        """Return ``W · t`` as a float32 NumPy array, shape ``(n, dim_text)``."""
        t = torch.as_tensor(np.asarray(triple_vecs), dtype=torch.float32,
                            device=self.device).reshape(-1, self.dim_kg)
        with torch.no_grad():
            out = self.W(t)
        out = out.detach().cpu().numpy().astype("float32")
        assert np.isfinite(out).all(), "non-finite projected vectors"
        return out

    # -- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        """Save ``W`` and the hyper-parameters needed to reproduce ``project``."""
        np.savez(
            path,
            W=self.W.weight.detach().cpu().numpy(),
            dim_kg=np.asarray(self.dim_kg),
            dim_text=np.asarray(self.dim_text),
            tau=np.asarray(self.tau),
            lr=np.asarray(self.lr),
            epochs=np.asarray(self.epochs),
            neg=np.asarray(self.neg),
            seed=np.asarray(self.seed),
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "CrossModalAligner":
        """Load a model previously written by :meth:`save`."""
        with np.load(path) as data:
            model = cls(
                dim_kg=int(data["dim_kg"]),
                dim_text=int(data["dim_text"]),
                tau=float(data["tau"]),
                lr=float(data["lr"]),
                epochs=int(data["epochs"]),
                neg=int(data["neg"]),
                seed=int(data["seed"]),
                device=device,
            )
            weight = data["W"]

        with torch.no_grad():
            model.W.weight.copy_(
                torch.as_tensor(weight, dtype=torch.float32, device=model.device)
            )
        return model


def train_alignment(
    query_vecs: np.ndarray,
    pos_idx: list[np.ndarray],
    neg_idx: list[np.ndarray],
    triple_vecs: np.ndarray,
    cfg: Config,
    device: str = "cpu",
) -> tuple[CrossModalAligner, list[float]]:
    """Train a :class:`CrossModalAligner` from ``cfg`` and return ``(model, losses)``.

    The caller is responsible for freezing/saving the model (e.g. to
    ``cache/alignment_aspectj.npz``).
    """
    model = CrossModalAligner(
        dim_kg=cfg.dim,
        dim_text=effective_dim_text(cfg),
        tau=cfg.align_tau,
        lr=cfg.align_lr,
        epochs=cfg.align_epochs,
        neg=cfg.align_neg,
        seed=cfg.seed,
        device=device,
    )
    losses = model.fit(query_vecs, pos_idx, neg_idx, triple_vecs)
    return model, losses
