"""Global configuration for the MBL_CKG method-level defect localizer.

Produces the :class:`Config` dataclass, the default :data:`CONFIG` instance and
the small path helpers used throughout the pipeline.
"""
import dataclasses
import math
import os
from dataclasses import dataclass, field


#: Frozen snapshot commit per dataset: the first commit at or after the dataset's
#: last fix commit, so every fix commit is an ancestor of the graph snapshot and
#: code drift between a fix and the snapshot is minimal.
SNAPSHOT_COMMITS = {
    "AspectJ": "7d8b14cc98a2f377c83156f099598623f4623a49",
    "SWT": "e367ec951dc28cb4e1c9a53c24d1c687b21dcd37",
    "Eclipse_Platform_UI": "4d5dee2b51e5f04f33e7b3134bc818d6e977b3c7",
}


def default_snapshot(dataset: str) -> str:
    """Snapshot commit for *dataset*, or AspectJ's when it is unknown."""
    return SNAPSHOT_COMMITS.get(dataset, SNAPSHOT_COMMITS["AspectJ"])


@dataclass
class Config:
    dataset: str = "AspectJ"
    dataset_dir: str = "dataset"
    repos_dir: str = "repos"
    cache_dir: str = "cache"
    # ``None`` means "use the dataset's frozen snapshot" (:data:`SNAPSHOT_COMMITS`).
    snapshot_commit: str | None = None
    dim: int = 300
    seed: int = 42
    transh_margin: float = 1.0
    transh_lr: float = 1e-3
    transh_epochs: int = 50
    transh_neg: int = 5
    align_tau: float = 0.1
    align_lr: float = 1e-3
    align_epochs: int = 100
    align_neg: int = 10
    codebert_model: str = "microsoft/codebert-base"
    # The HF commit the CodeBERT weights are pinned to.  ``from_pretrained`` with
    # no revision resolves through ``refs/main``, so an upstream commit would
    # silently change every CodeBERT score -- both the default query weighting
    # and axis B's query vectors -- without touching a line of this repo.  This
    # is the commit the recorded numbers were produced with.
    codebert_revision: str = "3b0952feddeffad0063f274080e3c23d75e7eb39"
    # Aggregation weights: the paper's formula (3) is the plain arithmetic mean
    # over a method's own triples, so the class/package decay terms default off.
    agg_direct: float = 1.0
    agg_class: float = 0.0
    agg_package: float = 0.0
    # Axis H: weight of the *method's own entity* term, ``cos(q, W·E[m])``,
    # added to the triple-mean term.  A method's triple mean mixes its own
    # embedding with its class's embedding and several relation vectors, which
    # dilutes the method's own semantics; this term gives it back.  ``0.0`` (the
    # default) is the frozen path: the term is not built and the score is
    # byte-identical to before.
    agg_entity: float = 0.0
    restrict_candidates: bool = True
    # --- ablation switches (defaults reproduce current behaviour) ---
    ablate_query: str = "full"        # full | rule_only | cb_only | nqr
    qvec: str = "w2v"                 # w2v | codebert
    rel_info: str = "on"              # on | off | entities   (nRI)
    projection: str = "learned"       # learned | none      (no_W)
    aggregation: str = "mean"         # mean | max | attn
    attn_tau: float = 0.1             # softmax temperature for `attn`
    # Axis G (``g_heldout``): fraction of the reports, taken chronologically,
    # that ``W`` is *trained* on.  The remainder is the held-out test set.  There
    # is no validation split: ``W``'s hyper-parameters are fixed constants (no
    # search), so a train/test split is all the protocol needs.  1.0 (the
    # default) trains on every report, i.e. today's behaviour, and writes the
    # frozen, un-namespaced artifacts.
    w_train_frac: float = 1.0
    # The variant tag this Config corresponds to, or ``None`` for the plain
    # default configuration (see :func:`variant_config`).  Excluded from
    # ``__eq__``/``repr`` so a variant stays equal to the base it was derived
    # from; stages read it to decide which artifact they own.
    kind: str | None = field(init=False, compare=False, repr=False, default=None)
    # A convenience mirror of ``kind is not None``; kept on the shipped
    # ``Config`` surface (a test pins it) but currently has no readers.
    verbose: bool = field(init=False, compare=False, repr=False, default=False)

    def __post_init__(self) -> None:
        if self.snapshot_commit is None:
            self.snapshot_commit = default_snapshot(self.dataset)
        # A fraction of 0 trains on nothing and >1 asks for more reports than
        # exist; both are meaningless, so only (0, 1] is accepted.
        if not 0 < self.w_train_frac <= 1:
            raise ValueError(
                f"w_train_frac must be in (0, 1], got {self.w_train_frac!r}"
            )
        self.verbose = self.kind is not None


CONFIG = Config()


def environment_fingerprint(cfg: Config) -> dict:
    """The recorded provenance of a metrics run: environment + inputs.

    Stamped into every ``metrics_<ds>[.<tag>].json`` so a stored number can be
    traced back to the interpreter, library versions and configuration that
    produced it.  Without it the cache is a bare float with no way to tell which
    environment wrote it (the artifacts are gitignored, so git records nothing).

    Deliberately *not* a hash of the data: the dataset is pinned by
    ``snapshot_commit``, and the numeric sources that are not (the Word2Vec
    cache, the CodeBERT revision) are named explicitly.  Imported lazily so
    ``config`` stays importable without torch/transformers installed.
    """
    import platform

    def version(module_name: str) -> str | None:
        try:
            module = __import__(module_name)
        except Exception:  # noqa: BLE001 - a missing dep is recorded as absent
            return None
        return getattr(module, "__version__", "unknown")

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "versions": {
            name: version(name)
            for name in ("gensim", "numpy", "torch", "transformers")
        },
        "seed": cfg.seed,
        "dataset": cfg.dataset,
        "snapshot_commit": cfg.snapshot_commit,
        "w_train_frac": cfg.w_train_frac,
        "codebert_model": cfg.codebert_model,
        "codebert_revision": cfg.codebert_revision,
        "variant": cfg.kind,
    }


def effective_dim_text(cfg: Config) -> int:
    """Width of the text-space query vector under *cfg*.

    Word2Vec queries are ``cfg.dim`` wide, but a CodeBERT ``[CLS]`` query vector
    (axis B, ``qvec="codebert"``) is 768 wide and the projection
    ``W: dim_kg -> dim_text`` must map onto that width.  Derived from ``qvec``
    rather than stored, so it can never disagree with the query-vector source.
    """
    if cfg.qvec == "codebert":
        return 768
    return cfg.dim


def paths(cfg: Config) -> dict:
    """Return the principal project directories as a dict."""
    return {
        "dataset_dir": cfg.dataset_dir,
        "repos_dir": cfg.repos_dir,
        "cache_dir": cfg.cache_dir,
    }


def cache_path(cfg: Config, name: str) -> str:
    """Return the path of cache file *name* inside ``cfg.cache_dir``.

    The frozen path helper: it knows nothing about ablation tags or the training
    protocol, so every caller that must address the *default* artifact (or a
    non-artifact cache such as ``gt_<ds>.json``) keeps going through here.
    """
    return os.path.join(cfg.cache_dir, name)


def protocol_dir(cfg: Config) -> str | None:
    """The subdirectory the *held-out* protocol writes into, or ``None``.

    ``None`` for the default protocol (``w_train_frac == 1.0``), whose artifacts
    stay exactly where they have always been — that is what keeps the frozen
    path byte-identical.  Otherwise ``h<frac:g>`` (e.g. ``h0.7``), so the two
    protocols are two complete, non-colliding result sets and a held-out run can
    never overwrite a frozen artifact.
    """
    if cfg.w_train_frac == 1.0:
        return None
    return f"h{cfg.w_train_frac:g}"


def artifact_path(cfg: Config, name: str) -> str:
    """Variant- and protocol-aware :func:`cache_path`.

    Two independent decorations, applied in this order:

    1. **protocol namespace** — under the held-out protocol (``w_train_frac``
       other than 1.0) the file lands in the ``h<frac>`` subdirectory (see
       :func:`protocol_dir`); at the default it lands directly in the cache dir.
    2. ``.<tag>`` **before** the extension, as before.

    So a held-out ``d_max`` metrics file is ``cache/h0.7/metrics_aspectj.d_max.json``
    and an untagged held-out one is ``cache/h0.7/metrics_aspectj.json``.  The
    recursion goes *through* :func:`cache_path` rather than editing it, so the
    frozen helper's behaviour cannot drift.

    ``queries_<ds>.json`` is deliberately routed around the namespace (see
    :func:`run._query_path`), because the query vectors do not depend on how
    ``W`` is trained; it is built from :func:`tagged_name` directly instead.
    """
    return cache_path(cfg, protocol_name(cfg, tagged_name(cfg, name)))


def protocol_name(cfg: Config, name: str) -> str:
    """*name* prefixed with the held-out namespace directory, or unchanged.

    ``cache/h<frac>/<name>`` under the held-out protocol, plain *name* at the
    default.  Split out from :func:`artifact_path` so a caller that must place an
    artifact in the protocol namespace while skipping the variant suffix (an axis
    that does not own the artifact but still runs under the held-out protocol)
    can compose just the namespace.
    """
    directory = protocol_dir(cfg)
    if directory is None:
        return name
    # Compose into the *name* so :func:`cache_path` does the single join.  (Do
    # NOT rebuild ``cfg`` with ``dataclasses.replace``: it would drop
    # ``kind``/``verbose``, which are ``init=False``.)
    return os.path.join(directory, name)


def tagged_name(cfg: Config, name: str) -> str:
    """*name* with ``cfg``'s variant tag inserted **before** the extension.

    The plain configuration (``cfg.kind is None``) keeps the unsuffixed name, so
    the default path's artifacts never move; a variant yields e.g.
    ``queries_aspectj.a_cb_only.json``.  Namespace-free by design, so a caller
    that must skip the protocol namespace (queries) can still get the suffix.
    """
    if cfg.kind is None:
        return name
    stem, dot, ext = name.rpartition(".")
    if not dot:  # no extension to insert before
        return f"{name}.{cfg.kind}"
    return f"{stem}.{cfg.kind}.{ext}"


# --------------------------------------------------------------------------- #
# Ablation variants: tags, tables and artifact naming
# --------------------------------------------------------------------------- #

#: Ablation axes -> their variant tags.  ``full`` is the default path: it is the
#: first tag of every axis, sets no switch, and names artifacts without a suffix.
AXES: dict[str, tuple[str, ...]] = {
    "A": ("full", "a_rule_only", "a_cb_only", "a_decay"),
    "B": ("full", "b_cb_vec"),
    "C": ("full", "c_no_W"),
    "D": ("full", "d_max", "d_attn<tau>"),
    "E": ("full", "e_nqr"),
    "F": ("full", "f_nri", "f_nri_entities"),
    # Axis G is not a switch on the method but the training protocol itself: it
    # re-trains ``W`` on the chronologically first ``w_train_frac`` of the
    # reports and evaluates on the rest.  Every other axis can be run under it
    # via ``--w-train-frac``.
    "G": ("full", "g_heldout"),
    # Axis H: the method's own entity as its own additive term.  All four tags
    # are eval-only -- they change the score, not the query or ``W``.
    "H": ("full", "h_entity", "h_entity_x2", "h_entity_x0.5", "h_entity_only"),
}

#: Variant tag -> axis letter.  ``d_attn<tau>`` is a family handled by prefix in
#: :func:`variant_config`; it has no literal entry here, so a concrete tag must
#: be built with :func:`attn_tag` and carries its τ in the tag itself.
TAGS: dict[str, str] = {
    tag: axis for axis, tags in AXES.items() for tag in tags
    if tag != "full" and "<tau>" not in tag
}

#: Every variant tag in axis order, then declared order (the ``d_attn<tau>``
#: family keeps its declared place inside axis D).  ``full`` is excluded: it
#: selects no switch and writes the unsuffixed default artifacts rather than a
#: variant's.  ``d_attn<tau>`` stays a placeholder here; callers build a concrete
#: tag with :func:`attn_tag` and route it to axis D.
ALL_TAGS: list[str] = [
    t for a in sorted(AXES) for t in AXES[a] if t != "full"
]

#: Variant tag -> the fields overriding the base ``Config``.  Each axis changes
#: exactly its own switch, so two axes never contaminate each other's row.
_VARIANT_SWITCHES: dict[str, dict[str, object]] = {
    "a_rule_only": {"ablate_query": "rule_only"},
    "a_cb_only": {"ablate_query": "cb_only"},
    # The class/package decay row of formula (4): every other switch is the
    # complete method (full query, learned W, mean aggregation) and only the
    # aggregation weights move, so ``full`` vs ``a_decay`` isolates the decay
    # terms -- the paper's "decay hurts" comparison.  Evaluated last on axis A,
    # so the shared full queries/alignment it reads already exist on disk.
    "a_decay": {"agg_class": 0.5, "agg_package": 0.25},
    "b_cb_vec": {"qvec": "codebert"},
    "c_no_W": {"projection": "none"},
    "d_max": {"aggregation": "max"},
    "e_nqr": {"ablate_query": "nqr"},
    "f_nri": {"rel_info": "off"},
    # The paper's RQ3 control: *only* code entities, no inter-relations at all.
    # ``f_nri`` above is the weaker variant (it keeps ``h⊥``, so the relation
    # hyperplane geometry and every neighbour edge still reach the localizer);
    # this one scores a method by its own entity vector on an entity-only graph.
    "f_nri_entities": {"rel_info": "entities"},
    "g_heldout": {"w_train_frac": 0.7},
    # Axis H: the method's own entity gets its own additive term.  Each tag sets
    # exactly the weights it moves, so ``config_diff`` records only those, and
    # all four leave the query and ``W`` alone (eval-only).
    "h_entity": {"agg_entity": 1.0, "agg_direct": 1.0},
    "h_entity_x2": {"agg_entity": 2.0},
    "h_entity_x0.5": {"agg_entity": 0.5},
    "h_entity_only": {"agg_entity": 1.0, "agg_direct": 0.0},
}

#: The ``d_attn<tau>`` family: prefix plus a ``:g``-formatted τ, e.g. ``d_attn0.1``.
_ATTN_PREFIX = "d_attn"


def attn_tag(tau: float) -> str:
    """The tag of a softmax-attention variant at temperature *tau*."""
    return f"{_ATTN_PREFIX}{tau:g}"


def _variant(tag: str | None, base: Config, **switches: object) -> Config:
    """``base`` with *switches* applied, tagged *tag* (``None`` = plain).

    ``kind``/``verbose`` are ``init=False``, so :func:`dataclasses.replace`
    cannot carry them; they are set here after the swap, which keeps one plumbing
    path for :func:`variant_config` and the later ``--ablate`` driver.
    """
    variant = dataclasses.replace(base, **switches)
    variant.kind = tag
    variant.verbose = tag is not None
    return variant


def variant_config(tag: str, base: Config) -> Config:
    """Return *base* configured for ablation variant *tag*.

    ``full`` returns *base*'s configuration untagged (no suffix); every other
    tag sets exactly its own axis's switches.  ``d_attn<tau>`` parses its τ back
    to the **exact** float baked into the tag — the round-trip is asserted, so a
    tag can never silently re-key the cache with a different τ.
    """
    if tag == "full":
        return _variant(None, base)
    if tag.startswith(_ATTN_PREFIX):
        text = tag[len(_ATTN_PREFIX):]
        try:
            tau = float(text)
        except ValueError:
            tau = None
        # A NaN/inf τ (``float("nan")`` parses) is as unusable as a missing one.
        # A non-positive τ is worse: both ``d_attn0`` and ``d_attn-1`` round-trip
        # cleanly, but τ=0 divides every method's exp (``(sim - m)/0``) by zero,
        # silently collapsing every score to a finite ``0.0``, and τ<0 weights a
        # 0.9-similarity triple above a 1.0 one (``1/sim``).  Reject both.
        if tau is None or not math.isfinite(tau) or tau <= 0:
            raise ValueError(f"unknown ablation tag: {tag!r}")
        if attn_tag(tau) != tag:
            raise ValueError(
                f"unknown ablation tag: {tag!r} (τ does not round-trip to "
                f"{attn_tag(tau)!r})"
            )
        return _variant(tag, base, aggregation="attn", attn_tau=tau)
    if tag in _VARIANT_SWITCHES:
        return _variant(tag, base, **_VARIANT_SWITCHES[tag])
    raise ValueError(f"unknown ablation tag: {tag!r}")

