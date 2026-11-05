"""Cosine similarity and method-level aggregation of triple scores.

Implements paper §4.3.3 / formula (3) and spec §4[4].  After cross-modal
alignment (:mod:`alignment`) the defect-report query vector ``q`` and the
projected knowledge-graph triple vectors ``W t_j`` live in the same text space;
:func:`triple_similarities` scores each triple by their cosine.  The scores are
then aggregated to the **method** level by :class:`Localizer`.

For a method ``m`` the score is

    score(m) = agg_direct  * mean(sim over m's direct triples)
             + agg_class   * mean(sim over triples touching m's enclosing Class)
             + agg_package * mean(sim over triples touching m's enclosing Package)

where a term whose triple set is empty contributes ``0`` (never ``NaN``).  With
``agg_class = agg_package = 0`` this degenerates to the paper's pure arithmetic
mean over the method's own triples (formula 3).

The per-term ``mean`` is the paper's reducer; the ablation switch
``cfg.aggregation`` replaces it with a per-method ``max`` or a closed-form
softmax ``attn`` (temperature ``cfg.attn_tau``), so the arithmetic mean's
behaviour can be compared against them.  Only ``mean`` supports the
class/package decay terms.

Attribution rules
-----------------
* **direct** — a triple whose head or tail is the method node, or a member node
  the method owns (a ``Variable`` / ``Parameter`` / ``Comment`` attached by
  ``hasVariable`` / ``hasParameter`` / ``hasComment``).
* **class** — a triple whose head or tail is the method's enclosing ``Class``
  (found by reversing ``hasMethod``), *excluding* the ``hasClass`` containment
  edge that links the class to its package.
* **package** — a triple whose head or tail is the enclosing ``Package`` (found
  by reversing ``hasClass``), likewise excluding ``hasClass`` containment edges.

Containment (``hasClass``) edges are pure structural membership and carry no
feature content of their own, so they are not counted as class- or
package-level evidence.  (With the current :mod:`kg_builder` schema a Package
node only ever emits ``hasClass`` edges, so the package term is inert unless a
future schema gives packages other relations — see the task report.)

All per-method triple sets are precomputed once in :meth:`Localizer.__init__`;
:meth:`Localizer.rank` is then a vectorised cosine plus a handful of
``np.bincount`` reductions — no per-call graph walk.
"""

from __future__ import annotations

import numpy as np

from config import Config

__all__ = ["triple_similarities", "Localizer"]

_EPS = 1e-12
_CONTAINMENT = "hasClass"
_MEMBER_RELATIONS = frozenset({"hasVariable", "hasParameter", "hasComment"})
#: Aggregation reducers: the paper's arithmetic mean, per-method max, and
#: closed-form softmax attention (:meth:`Localizer._reduce_attn`).
_AGGREGATIONS = frozenset({"mean", "max", "attn"})


def _row_norms(p: np.ndarray) -> np.ndarray:
    """Row norms of 2-D *p* by a fused multiply-reduce.

    Same value as ``np.linalg.norm(p, axis=1)`` but ~3x faster on this shape,
    which matters because this reduction over the whole ``(n_triples, dim)``
    matrix -- not the matvec -- dominates a ranking pass.
    """
    return np.sqrt(np.einsum("ij,ij->i", p, p))


def _cosine_rows(q_unit: np.ndarray, p: np.ndarray, pn: np.ndarray) -> np.ndarray:
    """Cosines of a unit query against every row of *p*, given row norms *pn*.

    A zero-norm row yields ``0`` (the ``where=`` guard), never ``NaN``.
    """
    dots = p @ q_unit
    return np.divide(dots, pn, out=np.zeros(p.shape[0], dtype="float64"),
                     where=pn > _EPS)


def _unit(q: np.ndarray) -> np.ndarray:
    """Unit vector along *q*; a zero-norm *q* stays all-zero (never ``NaN``)."""
    norm = np.linalg.norm(q)
    if norm <= _EPS:
        return np.zeros_like(q)
    return q / norm


def triple_similarities(q: np.ndarray, projected: np.ndarray) -> np.ndarray:
    """Cosine similarity of *q* against each row of *projected*.

    Parameters
    ----------
    q:
        Query vector, shape ``(dim,)``.
    projected:
        Projected triple vectors ``W t_j``, shape ``(n_triples, dim)``.

    Returns
    -------
    np.ndarray
        Float array of shape ``(n_triples,)``.  A zero-norm row yields ``0``.

    Notes
    -----
    Cosine is scale-invariant in the row, so the projection ``W t_j`` needs no
    per-row normalisation *before* the dot product: the row norm is folded into
    the single matvec instead, as ``(p_j . q_unit) / ||p_j||``.  This avoids
    materialising a full ``(n_triples, dim)`` copy of the normalised matrix
    (``p_unit``) and keeps the pass over ``p`` to a matvec plus the row-norm
    reduction.  Zero rows are still handled exactly as before: the ``where=``
    guard leaves their similarity at ``0``.

    Ranking a whole dataset should go through :meth:`Localizer.iter_scores`
    instead, which computes the row norms once for all queries.
    """
    q = np.asarray(q, dtype="float64").reshape(-1)
    p = np.asarray(projected, dtype="float64")
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.ndim != 2:
        raise ValueError(f"projected must be 2-D, got shape {p.shape}")
    if p.shape[0] and p.shape[1] != q.shape[0]:
        raise ValueError(
            f"q has dim {q.shape[0]} but projected rows have dim {p.shape[1]}"
        )
    return _cosine_rows(_unit(q), p, _row_norms(p))


class Localizer:
    """Rank methods by aggregating cosine similarities to projected triples.

    Parameters
    ----------
    kg:
        Knowledge graph as returned by :func:`kg_builder.load_kg`: ``nodes``
        (each ``{"id", "name", "type", ...}``) and ``triples``
        (``[head_id, relation, tail_id]``).
    cfg:
        Pipeline configuration; ``agg_direct`` / ``agg_class`` / ``agg_package``
        are the aggregation weights.
    """

    def __init__(self, kg: dict, cfg: Config,
                 entity_vectors: np.ndarray | None = None) -> None:
        self.kg = kg
        self.cfg = cfg

        # Axis H: the method's own entity as its own additive term.  ``0.0``
        # (the default) must build nothing, so the frozen path's score is
        # byte-identical; a non-zero weight without the vectors is refused
        # rather than silently dropping the term (that would report "no change"
        # for a variant that was never actually scored).
        self.agg_entity = float(getattr(cfg, "agg_entity", 0.0))
        self._entity_vectors = entity_vectors

        # The reducer is the variant switch of axis D.  ``mean`` is the paper's
        # formula (3); ``max`` and ``attn`` replace the per-term mean, so the
        # class/package decay terms (which are means too) have no meaning under
        # them -- a mistyped variant that set one would otherwise be silently
        # compared against the pure-mean baseline, so raise instead.
        self.aggregation = getattr(cfg, "aggregation", "mean")
        self.attn_tau = getattr(cfg, "attn_tau", 0.1)
        if self.aggregation not in _AGGREGATIONS:
            raise ValueError(f"unknown aggregation: {self.aggregation!r}")
        if self.aggregation != "mean" and (
            cfg.agg_class != 0 or cfg.agg_package != 0
        ):
            raise ValueError(
                f"aggregation={self.aggregation!r} replaces the per-term mean, "
                f"so agg_class/agg_package must be 0, got "
                f"agg_class={cfg.agg_class!r}, agg_package={cfg.agg_package!r}"
            )
        if self.agg_entity != 0.0:
            if entity_vectors is None:
                raise ValueError(
                    f"agg_entity={self.agg_entity!r} requires entity_vectors "
                    f"(one row per Method); pass them to score the method's own "
                    f"entity term"
                )
            entity_vectors = np.asarray(entity_vectors, dtype="float64")
            if entity_vectors.ndim != 2:
                raise ValueError(
                    f"entity_vectors must be 2-D (one row per Method), got "
                    f"shape {entity_vectors.shape}"
                )
            if entity_vectors.shape[0] != len(
                [n for n in kg["nodes"] if n.get("type") == "Method"]
            ):
                raise ValueError(
                    f"agg_entity={self.agg_entity!r} needs one entity vector per "
                    f"Method: got {entity_vectors.shape[0]} rows for "
                    f"{len([n for n in kg['nodes'] if n.get('type') == 'Method'])} "
                    f"methods"
                )
            self._entity_vectors = entity_vectors
            self._entity_norms = _row_norms(entity_vectors)

        nodes = kg["nodes"]
        triples = kg["triples"]
        self.n_triples = len(triples)

        self._type = {int(n["id"]): n.get("type") for n in nodes}
        # Methods in a deterministic order (by node id).
        self._method_ids = [
            int(n["id"]) for n in nodes if n.get("type") == "Method"
        ]
        self._method_pos = {m: i for i, m in enumerate(self._method_ids)}
        self._method_id_array = np.asarray(self._method_ids, dtype="int64")
        self.n_methods = len(self._method_ids)

        class_ids = {
            int(n["id"]) for n in nodes if n.get("type") == "Class"
        }
        package_ids = {
            int(n["id"]) for n in nodes if n.get("type") == "Package"
        }

        # -- structural resolution (reverse hasMethod / reverse hasClass) ----
        class_of_method: dict[int, int] = {}
        package_of_class: dict[int, int] = {}
        # member node -> owning method (for hasVariable/hasParameter/hasComment)
        member_owner: dict[int, int] = {}

        class_inc: dict[int, list[int]] = {}
        package_inc: dict[int, list[int]] = {}
        direct: dict[int, list[int]] = {m: [] for m in self._method_ids}

        for j, triple in enumerate(triples):
            h, rel, t = int(triple[0]), triple[1], int(triple[2])

            if rel == "hasMethod":
                if self._type.get(t) == "Method" and self._type.get(h) == "Class":
                    class_of_method[t] = h
            elif rel == _CONTAINMENT:
                if self._type.get(t) == "Class" and self._type.get(h) == "Package":
                    package_of_class[t] = h
            elif rel in _MEMBER_RELATIONS:
                if self._type.get(h) == "Method":
                    member_owner[t] = h

            # -- direct attribution (method node or a member it owns) -------
            endpoints = (h,) if h == t else (h, t)
            seen = set()
            for node in endpoints:
                owner = node if self._type.get(node) == "Method" else member_owner.get(node)
                if owner is not None and owner in direct and owner not in seen:
                    seen.add(owner)
                    direct[owner].append(j)

            # -- class / package attribution (skip containment edges) -------
            if rel != _CONTAINMENT:
                for node in endpoints:
                    if node in class_ids:
                        class_inc.setdefault(node, []).append(j)
                    if node in package_ids:
                        package_inc.setdefault(node, []).append(j)

        self._class_of_method = class_of_method
        self._package_of_class = package_of_class

        # -- flatten per-method triple sets into arrays for vectorisation ---
        # Only the term that is actually switched on is built: with the default
        # weights (1.0 / 0.0 / 0.0) the class and package sets are dead weight,
        # and the class set by itself is ~29 M entries on SWT.
        # Entries are ``(name, weight, reducer, flat)``.
        self._terms = []
        if self.cfg.agg_direct:
            self._terms.append(
                ("direct", self.cfg.agg_direct, self.aggregation,
                 self._flatten(direct))
            )
        class_sets = package_sets = None
        if self.cfg.agg_class:
            class_sets = {
                m: class_inc.get(class_of_method.get(m), []) for m in self._method_ids
            }
            self._terms.append(
                ("class", self.cfg.agg_class, self.aggregation,
                 self._flatten(class_sets))
            )
        if self.cfg.agg_package:
            package_sets = {}
            for m in self._method_ids:
                pkg = package_of_class.get(class_of_method.get(m))
                package_sets[m] = package_inc.get(pkg, []) if pkg is not None else []
            self._terms.append(
                ("package", self.cfg.agg_package, self.aggregation,
                 self._flatten(package_sets))
            )

    # -- construction helpers ---------------------------------------------
    def _flatten(self, per_method):
        """Flatten ``{method_id: [triple_idx, ...]}`` into (rows, cols, weights).

        *rows* are positions into :attr:`_method_ids`, *cols* are triple
        indices and *weights* are ``1/len`` so that ``np.bincount`` yields the
        arithmetic mean per method.  Empty input yields empty arrays.
        """
        rows: list[int] = []
        cols: list[int] = []
        weights: list[float] = []
        for m, idxs in per_method.items():
            pos = self._method_pos[m]
            w = 1.0 / len(idxs) if idxs else 0.0
            for j in idxs:
                rows.append(pos)
                cols.append(j)
                weights.append(w)
        return (
            np.asarray(rows, dtype="int64"),
            np.asarray(cols, dtype="int64"),
            np.asarray(weights, dtype="float64"),
        )

    # -- scoring -----------------------------------------------------------
    def _term(self, sim: np.ndarray, flat) -> np.ndarray:
        """Aggregate ``sim`` over one triple set: ``(n_triples,) -> (n_methods,)``.

        ``np.bincount`` sums each method's memberships in triple-index order,
        which is what the per-query path does -- the order matters, because
        near-tied methods then break ties identically and the reported MAP/MRR
        stay reproducible.  (A sparse matrix product computes the same mean but
        sums in another order; the ranking change alone moved AspectJ MAP from
        0.179983 to 0.180017.)
        """
        rows, cols, weights = flat
        if rows.size == 0:
            return np.zeros(self.n_methods, dtype="float64")
        return np.bincount(
            rows, weights=sim[cols] * weights, minlength=self.n_methods
        )

    def _reduce_max(self, sim: np.ndarray, flat) -> np.ndarray:
        """Per-method **max** of ``sim`` over its triple set, shape ``(n_methods,)``.

        The accumulator starts at ``-inf`` so a method whose triples are all
        negative keeps its true (negative) max rather than being floored to the
        accumulator's init; methods owning no triple keep the sentinel and are
        then masked to exactly ``0`` -- the mean term's "no evidence" floor,
        and never ``NaN``.
        """
        rows, cols, _weights = flat
        out = np.full(self.n_methods, -np.inf, dtype="float64")
        if rows.size:
            np.maximum.at(out, rows, sim[cols])
        return np.where(np.isfinite(out), out, 0.0)

    def _reduce_attn(self, sim: np.ndarray, flat, tau: float) -> np.ndarray:
        """Per-method softmax-attention over its triple set, shape ``(n_methods,)``.

        Returns ``Σ_j w_j·sim_j`` with ``w_j = softmax_j(sim_j/τ)`` taken over
        that method's **own** triples.  The exponent subtracts the method's own
        max ``m`` before dividing by ``τ``: that leaves the softmax unchanged
        (it is shift-invariant) but keeps ``exp`` from overflowing, and it makes
        a ``τ -> 0`` tie between a method's strongest triples resolve to their
        shared value instead of ``0/0``.

        ``m`` is the true per-method max (the ``-inf`` sentinel keeps negatives
        exact); a method with no triple is masked to ``m == 0`` and has
        ``denom == 0``, so the ``where=`` guard leaves its score at ``0`` --
        never ``NaN``.
        """
        rows, cols, _weights = flat
        out = np.zeros(self.n_methods, dtype="float64")
        if rows.size == 0:
            return out
        m = np.full(self.n_methods, -np.inf, dtype="float64")
        np.maximum.at(m, rows, sim[cols])
        m = np.where(np.isfinite(m), m, 0.0)
        shifted = np.exp((sim[cols] - m[rows]) / tau)
        denom = np.bincount(rows, weights=shifted, minlength=self.n_methods)
        num = np.bincount(rows, weights=shifted * sim[cols], minlength=self.n_methods)
        return np.divide(num, denom, out=out, where=denom > 0)

    def _prepare(self, queries, projected):
        """Validate a query batch against the projection; return its row norms.

        Returns ``(queries_2d, proj_2d, row_norms)``.  Both :meth:`scores` and
        :meth:`iter_scores` route through here so a dataset pass computes the
        triple row norms exactly once instead of once per query.
        """
        proj = np.asarray(projected, dtype="float64")
        if len(proj) != self.n_triples:
            raise ValueError(
                f"projected has {len(proj)} rows but kg has {self.n_triples} triples"
            )
        queries = np.atleast_2d(np.asarray(queries, dtype="float64"))
        if proj.shape[0] and queries.shape[1] != proj.shape[1]:
            raise ValueError(
                f"queries have dim {queries.shape[1]} but projected rows have "
                f"dim {proj.shape[1]}"
            )
        return queries, proj, _row_norms(proj)

    def scores(self, q: np.ndarray, projected: np.ndarray) -> np.ndarray:
        """Return the aggregated score of every method, shape ``(n_methods,)``."""
        queries, proj, pn = self._prepare(np.asarray(q).reshape(1, -1), projected)
        return self._scores_row(queries[0], proj, pn)

    def iter_scores(self, queries: np.ndarray, projected: np.ndarray):
        """Yield one ``(n_methods,)`` score row per query, in order.

        The cosine pass shares one :func:`_row_norms` computation over the whole
        ``(n_triples, dim)`` matrix across every query -- that reduction, not the
        matvec, is what dominates ranking a dataset.  Rows are yielded rather
        than stacked so a caller that only needs one ranking at a time (the whole
        eval stage) holds ``O(n_methods)``, not ``O(n_queries * n_methods)``.
        """
        queries, proj, pn = self._prepare(queries, projected)
        for q in queries:
            yield self._scores_row(q, proj, pn)

    def _scores_row(
        self, q: np.ndarray, proj: np.ndarray, pn: np.ndarray
    ) -> np.ndarray:
        """Aggregated scores for one query row, shape ``(n_methods,)``."""
        sim = _cosine_rows(_unit(q), proj, pn)
        out = None
        if self.agg_entity != 0.0:
            # Axis H: the method's own entity, one term, computed first so a
            # variant with ``agg_direct=0`` still scores (the triple loop below
            # then contributes nothing and ``out`` is already set).
            ent = _cosine_rows(_unit(q), self._entity_vectors, self._entity_norms)
            out = self.agg_entity * ent
        if not self._terms:
            return (np.zeros(self.n_methods, dtype="float64")
                    if out is None else out)
        for _name, weight, reducer, flat in self._terms:
            if reducer == "mean":
                # The default path is frozen: exactly the original
                # ``weight * _term(...)``, so the np.bincount summation order
                # that decides near-tied rankings is unchanged.
                agg = self._term(sim, flat)
            elif reducer == "max":
                agg = self._reduce_max(sim, flat)
            else:  # "attn" -- validated in __init__
                agg = self._reduce_attn(sim, flat, self.attn_tau)
            term = weight * agg
            out = term if out is None else out + term
        return out

    def rank(self, q: np.ndarray, projected: np.ndarray) -> list[tuple[int, float]]:
        """Rank methods by descending aggregated score.

        Returns ``[(method_node_id, score), ...]`` for every node of type
        ``Method``, highest score first (ties broken by ascending node id).
        """
        return self.rank_from_scores(self.scores(q, projected))

    def rank_from_scores(
        self, scores: np.ndarray
    ) -> list[tuple[int, float]]:
        """Rank methods from an already computed row of :meth:`scores`.

        :meth:`iter_scores` hands out whole score rows, so callers that already
        hold one should order it directly rather than re-running the similarity
        pass through :meth:`rank`.
        """
        if scores.shape != (self.n_methods,):
            raise ValueError(
                f"scores must have shape ({self.n_methods},), got {scores.shape}"
            )
        # ``lexsort`` sorts by its last key first: score descending is primary,
        # node id ascending breaks ties -- the same order the earlier per-element
        # ``sorted`` produced, without 30k Python comparisons per query.
        ids = self._method_id_array
        order = np.lexsort((ids, -np.asarray(scores)))
        return [(int(ids[i]), float(scores[i])) for i in order]

