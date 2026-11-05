"""Staged CLI wiring the whole MBL_CKG pipeline end to end (Task 9).

Runs the dataset (``AspectJ`` by default) through the eight pipeline modules as
one of six stages::

    kg      snapshot -> cache/kg_aspectj.json            (kg_builder)
    transh  kg       -> cache/transh_aspectj.npz          (transh)
    query   reports  -> cache/queries_aspectj.json        (query_reformulator)
    align   kg+transh+query -> cache/alignment_aspectj.npz (alignment)
    eval    all of the above -> Top-1/5/10, MAP, MRR      (localizer + evaluate)
    all     runs kg, transh, query, align, eval in order

Every stage checks its input artifacts first and raises a
:class:`FileNotFoundError` telling the caller which stage to run when one is
missing (:func:`require_artifact`).

Two caches keep re-runs fast:

* ``cache/gt_aspectj.json`` — the resolved ground-truth map.  Resolving it costs
  ~2000 ``git diff`` subprocesses (minutes); it is loaded from disk whenever it
  exists and recomputed only with ``--rebuild-gt``.
* ``cache/w2v_aspectj.model`` — the Word2Vec used for query vectors, trained
  once with a fixed seed.

Ground-truth positive convention for alignment (decision R15): report ``i``'s
positives are **all** triples whose head or tail is any of that report's
ground-truth method node ids; negatives are ``cfg.align_neg`` triples sampled
with a seeded RNG from the triples that are not positives for that report.

``--ablate`` is a second, independent mode (Task 7): ``--ablate --axis A`` runs
only the stages axis A's variants need and appends their metrics to
``cache/ablation_<ds>.json``.  It never runs the ``full`` tag through a stage,
so the default path's artifacts stay frozen; its ``full`` row is read from the
cached default metrics instead of recomputed.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

from config import (
    AXES,
    Config,
    TAGS,
    artifact_path,
    attn_tag,
    cache_path,
    effective_dim_text,
    environment_fingerprint,
    protocol_dir,
    protocol_name,
    tagged_name,
    variant_config,
)
logger = logging.getLogger("run")

#: Characters XML 1.0 forbids outright.  The phpMyAdmin dumps carry a handful of
#: them inside code snippets (SWT.xml has 7 NULs plus 0x03/0x17/0x08), which make
#: the whole document unparsable; stripping just those bytes keeps the rest of
#: the (valid UTF-8) content intact.
_XML_INVALID = re.compile(rb"[\x00-\x08\x0b\x0c\x0e-\x1f]")

#: Stages that consume a cache file written by an earlier stage, in pipeline
#: order.  Used to give a precise "run --stage X first" message.
STAGES = ("kg", "transh", "query", "align", "eval", "all")


# --------------------------------------------------------------------------- #
# Dataset loading
# --------------------------------------------------------------------------- #

def _xml_path(cfg: Config) -> str:
    return os.path.join(cfg.dataset_dir, f"{cfg.dataset}.xml")


def _description_path(cfg: Config) -> str:
    return os.path.join(cfg.dataset_dir, f"{cfg.dataset}_description.json")


def _read_xml_rows(path: str) -> list[dict]:
    """Return one dict per ``<table name="...">`` row of the phpMyAdmin XML dump.

    The dump is read as bytes and stripped of characters XML forbids (the SWT and
    Eclipse_Platform_UI dumps carry stray NUL/control bytes inside code snippets,
    which make ``ET.parse`` abort).  Everything else is left untouched so the
    declared UTF-8 encoding still applies.
    """
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"dataset XML not found: {path}") from exc

    raw = _XML_INVALID.sub(b"", raw)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ValueError(f"dataset XML is not well-formed: {path}: {exc}") from exc

    rows: list[dict] = []
    for table in root.iter("table"):
        row = {
            column.attrib.get("name"): (column.text or "")
            for column in table
            if column.tag == "column"
        }
        if row:
            rows.append(row)
    return rows


def _read_descriptions(cfg: Config) -> dict:
    """Return the supplementary ``{bug_id: description}`` map (empty if absent)."""
    path = _description_path(cfg)
    if not os.path.exists(path):
        logger.warning("supplementary descriptions not found at %s", path)
        return {}
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def load_reports(cfg: Config) -> list[dict]:
    """Parse the dataset XML and merge supplementary descriptions.

    Returns one dict per row with the keys ``bug_id, summary, description,
    commit, files, result, report_timestamp`` (plus ``dataset``).  The XML
    ``description`` column is used when present; the supplementary JSON fills the
    rows where it is empty (120 of the 593 AspectJ rows).

    ``report_timestamp`` is the XML's ``report_timestamp`` column parsed to a
    **float** (all three datasets carry a numeric value for 100% of rows, so the
    fallback to ``0.0`` is only a safety net).  Float is chosen over the raw
    string because the held-out split must sort chronologically, and because a
    missing/odd value then still yields a total order instead of a ``TypeError``.
    It is additive: no existing caller reads it.
    """
    rows = _read_xml_rows(_xml_path(cfg))
    descriptions = _read_descriptions(cfg)

    reports: list[dict] = []
    for row in rows:
        description = row.get("description") or ""
        if not description.strip():
            description = descriptions.get(str(row.get("bug_id")), "") or ""
        try:
            report_timestamp = float(row.get("report_timestamp") or 0.0)
        except (TypeError, ValueError):
            report_timestamp = 0.0
        reports.append(
            {
                "bug_id": str(row.get("bug_id", "")),
                "summary": row.get("summary") or "",
                "description": description,
                "commit": row.get("commit") or "",
                "files": row.get("files") or "",
                "result": row.get("result") or "",
                "report_timestamp": report_timestamp,
                "dataset": cfg.dataset,
            }
        )
    return reports


def held_out_report_ids(reports, frac: float) -> tuple[set[str], set[str]]:
    """Split *reports* into ``(train_ids, test_ids)`` by **report time**.

    The held-out protocol trains ``W`` on the chronologically first *frac*
    fraction of the reports and scores only the remainder, so the evaluation
    pairs are strictly later than the training ones.  The XML row order is NOT
    chronological (AspectJ's first row is its *most recent* report), so the list
    must be sorted by ``report_timestamp`` and never sliced as given.

    ``train`` takes the first ``floor(frac * n)`` reports by count, ``test`` the
    rest; ties in the timestamp are resolved by the sort's stability (the input
    order), which keeps the split deterministic.  With ``frac == 1.0`` every id
    is in ``train`` and ``test`` is empty, i.e. today's all-data behaviour.  Pure
    (no I/O), so it can be unit-tested directly.
    """
    ordered = sorted(reports, key=lambda report: report["report_timestamp"])
    n_train = int(frac * len(ordered))
    train = {report["bug_id"] for report in ordered[:n_train]}
    test = {report["bug_id"] for report in ordered[n_train:]}
    return train, test


def require_artifact(path: str, stage: str) -> str:
    """Return *path* or raise ``FileNotFoundError`` naming the stage to run.

    The message always contains ``--stage {stage}`` so an operator knows exactly
    which command produces the missing artifact.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"missing artifact {path!r}: run --stage {stage} first"
        )
    return path


# --------------------------------------------------------------------------- #
# Word2Vec query model
# --------------------------------------------------------------------------- #

_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*|\d+")

_W2V_CACHE: dict[str, object] = {}


def _tokens(text: str) -> list[str]:
    """Lower-cased camelCase/underscore tokens of an identifier or sentence."""
    out: list[str] = []
    for run in _ALNUM_RE.findall(text or ""):
        for piece in _CAMEL_RE.split(run):
            if piece:
                out.append(piece.lower())
    return out


def _w2v_corpus(kg: dict, reports: list[dict]) -> list[list[str]]:
    """Sentences for the query Word2Vec: snapshot identifiers + bug text."""
    sentences: list[list[str]] = []
    for node in kg.get("nodes", ()):
        tokens = _tokens(str(node.get("name") or ""))
        if tokens:
            sentences.append(tokens)
    for report in reports:
        text = f"{report.get('summary', '')} {report.get('description', '')}"
        tokens = [t.lower() for t in _WORD_RE.findall(text)]
        if tokens:
            sentences.append(tokens)
    return sentences


def word2vec_model(cfg: Config, kg: dict):
    """Train (or load) the query Word2Vec, cached to ``cache/w2v_<ds>.model``.

    Deterministic (decision R17): ``workers=1`` and ``seed=cfg.seed``.  The
    corpus mixes snapshot identifiers with the bug reports' text so query terms
    written in prose (``console``, ``menu``) also have vectors.
    """
    from gensim.models import Word2Vec

    path = cache_path(cfg, f"w2v_{cfg.dataset.lower()}.model")
    cached = _W2V_CACHE.get(path)
    if cached is not None:
        return cached

    if os.path.exists(path):
        logger.info("loading Word2Vec from %s", path)
        model = Word2Vec.load(path)
    else:
        reports = load_reports(cfg)
        sentences = _w2v_corpus(kg, reports)
        logger.info("training Word2Vec on %d sentences", len(sentences))
        model = Word2Vec(
            sentences=sentences,
            vector_size=cfg.dim,
            window=5,
            min_count=1,
            workers=1,
            seed=cfg.seed,
            sg=0,
        )
        os.makedirs(cfg.cache_dir, exist_ok=True)
        model.save(path)
        logger.info("saved Word2Vec to %s", path)

    _W2V_CACHE[path] = model
    return model


# --------------------------------------------------------------------------- #
# Ground truth cache (R16)
# --------------------------------------------------------------------------- #

def _gt_path(cfg: Config) -> str:
    return cache_path(cfg, f"gt_{cfg.dataset.lower()}.json")


def load_ground_truth(cfg: Config, reports, kg, rebuild: bool = False):
    """Return ``(ground_truth, stats)``, using ``cache/gt_<ds>.json`` when present.

    The cache is keyed by the dataset's snapshot/commit set, so it is only
    invalidated by ``--rebuild-gt`` (or deleting the file).  Resolution itself
    is delegated to :func:`evaluate.resolve_ground_truth`.
    """
    from evaluate import resolve_ground_truth
    from repo_manager import RepoManager

    path = _gt_path(cfg)
    if os.path.exists(path) and not rebuild:
        logger.info("loading cached ground truth from %s", path)
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        ground_truth = {k: set(v) for k, v in payload["ground_truth"].items()}
        return ground_truth, payload.get("stats", {})

    repo = RepoManager(cfg.repos_dir)
    repo.ensure_cloned(cfg.dataset)
    # A blob-less partial clone would fetch each file's blob from the remote on
    # demand while resolving ground truth; replace it with a full clone first.
    repo.ensure_complete(cfg.dataset)
    ground_truth, stats = resolve_ground_truth(reports, repo, kg)

    os.makedirs(cfg.cache_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": cfg.dataset,
                "snapshot": cfg.snapshot_commit,
                "stats": stats,
                "ground_truth": {k: sorted(v) for k, v in ground_truth.items()},
            },
            handle,
        )
    logger.info("saved ground truth to %s", path)
    return ground_truth, stats


# --------------------------------------------------------------------------- #
# Stage helpers
# --------------------------------------------------------------------------- #

def _device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001 - CPU fallback is always safe
        pass
    return "cpu"


def _variant_path(cfg: Config, name: str) -> str:
    """Raw suffixed artifact path (:func:`config.artifact_path`).

    Suffixes whenever ``cfg`` carries a tag.  Artifacts that only *some* variants
    own (queries, alignment) go through :func:`_query_path` / :func:`_align_path`,
    which decide ownership by axis (ruling R19); this helper is for the files
    every variant owns by construction (``metrics_<ds>``).
    """
    return artifact_path(cfg, name)


def _kg_path(cfg: Config) -> str:
    return cache_path(cfg, f"kg_{cfg.dataset.lower()}.json")


def _transh_path(cfg: Config) -> str:
    # TransH training is variant-independent (nRI only drops ``r`` when exporting
    # triple vectors), so this path stays unsuffixed for every variant.
    return cache_path(cfg, f"transh_{cfg.dataset.lower()}.npz")


#: Tags that own a ``queries_<ds>.<tag>.json`` (spec §5.1): exactly the variants
#: whose axis re-runs ``stage_query`` (A/B/E).  Every other variant reads the
#: plain ``queries_<ds>.json``, because its axis never (re)produces one.
_QUERY_OWNING_TAGS = frozenset({"a_rule_only", "a_cb_only", "b_cb_vec", "e_nqr"})

#: Tags that own an ``alignment_<ds>.<tag>.npz`` (spec §5.1): the variants whose
#: axis re-trains ``W`` (A/B/E/F), plus axis G whose whole point is to re-train
#: ``W`` on a held-out subset.  C and D never run ``stage_align``, so they
#: read the plain ``alignment_<ds>.npz``.
_ALIGN_OWNING_TAGS = _QUERY_OWNING_TAGS | {"f_nri", "f_nri_entities", "g_heldout"}


def _owns_artifact(cfg: Config, owning_tags: frozenset[str]) -> bool:
    """Whether *cfg*'s variant owns (and so may suffix) one artifact kind.

    An artifact is variant-suffixed **iff the stage that produces it is in that
    axis's** :func:`axis_stages` (ruling R19).  C and D are eval-only, and F
    starts at align, so they must resolve to the plain ``full`` artifacts rather
    than to a suffixed name no stage will ever write — otherwise their eval dies
    in :func:`require_artifact` before scoring anything.  The two tag sets are
    the spec §5.1 lists; a tag outside them (``full``, the ``d_attn<tau>``
    family) never owns an artifact and reads the plain one.
    """
    return cfg.kind is not None and cfg.kind in owning_tags


def _query_path(cfg: Config) -> str:
    """Path of ``queries_<ds>[.<tag>].json``.

    **Deliberately NOT protocol-namespaced.**  The query vectors depend only on
    the report text (and the reformulator), not on how ``W`` is trained, so the
    held-out and default protocols share a single query file under ``cache/``.
    Namespacing it would duplicate byte-identical content in ``cache/h<frac>/``
    and force a needless re-run of ``stage_query`` — which costs ~130 minutes on
    Eclipse_Platform_UI.  This asymmetry with :func:`_align_path` / the metrics
    write / ``ablation_<ds>.json`` (which *do* follow the namespace) is
    intentional: do not "fix" it.
    """
    name = f"queries_{cfg.dataset.lower()}.json"
    if _owns_artifact(cfg, _QUERY_OWNING_TAGS):
        return cache_path(cfg, tagged_name(cfg, name))
    return cache_path(cfg, name)


def _align_path(cfg: Config) -> str:
    """Path of ``alignment_<ds>`` under the active tag **and** protocol.

    The suffix is owned by the axis (ruling R19: only A/B/E/F/G re-train ``W``);
    the **protocol namespace** applies to every configuration, because ``W``
    depends on the training split regardless of which axis is being run -- so a
    held-out run of an eval-only axis (C/D) still reads
    ``cache/h<frac>/alignment_<ds>.npz``, the artifact the held-out ``align``
    produced, and never the frozen one.
    """
    name = f"alignment_{cfg.dataset.lower()}.npz"
    if _owns_artifact(cfg, _ALIGN_OWNING_TAGS):
        return _variant_path(cfg, name)
    return cache_path(cfg, protocol_name(cfg, name))


def _load_kg(cfg: Config, stage: str = "kg") -> dict:
    from kg_builder import load_kg

    return load_kg(require_artifact(_kg_path(cfg), stage))


def _triples_and_vectors(kg: dict, transh_model, relation_info: bool = True,
                         rel_mode: str | None = None):
    """Return ``(triples, triple_vectors)`` with contiguous integer ids.

    The relation names in ``kg["triples"]`` are mapped to ids exactly as
    :func:`transh.train_transh` does (sorted), so the triple order/indices here
    match the order used to train the model.  *relation_info* is forwarded to
    :meth:`transh.TransH.triple_vectors`; ``False`` exports ``h⊥`` only (nRI).

    *rel_mode* is the ``cfg.rel_info`` switch and takes precedence when given:
    ``"entities"`` exports the raw entity embedding of each triple's **head**
    (the entity-only nRI control, ``f_nri_entities``), ``"off"`` is
    ``relation_info=False``, and anything else keeps the relation-inclusive
    vector.  The entities mode exists so the align stage can train ``W`` under
    the same entity-only signal the eval stage scores with.
    """
    raw = kg["triples"]
    relation_names = sorted({str(t[1]) for t in raw})
    rel_to_id = {name: i for i, name in enumerate(relation_names)}
    triples = [(int(t[0]), rel_to_id[str(t[1])], int(t[2])) for t in raw]
    if rel_mode == "entities":
        heads = [t[0] for t in triples]
        return triples, transh_model.entity_vectors(heads)
    if rel_mode == "off":
        relation_info = False
    return triples, transh_model.triple_vectors(triples, relation_info=relation_info)


def projected_matrix(cfg: Config, triple_vecs: np.ndarray,
                     aligner=None) -> np.ndarray:
    """Triple vectors in text space for scoring: ``W · t``, or ``t`` unchanged.

    Under the default ``projection="learned"`` (axis C on) this is exactly
    :meth:`CrossModalAligner.project`; a supplied *aligner* is required.  Under
    ``projection="none"`` (variant ``c_no_W``) the text and structure spaces are
    identified and the triple vectors are scored as they are — the identity, not
    a ``W = I`` matmul, so **no trained alignment artifact is needed at all**.

    The identity is only meaningful when the two spaces already agree in width,
    so a mismatch against :func:`config.effective_dim_text` is refused rather
    than silently scored (a CodeBERT query is 768-wide and cannot be compared
    with a 300-wide triple vector without a projection).
    """
    if cfg.projection == "none":
        dim_text = effective_dim_text(cfg)
        if triple_vecs.shape[1] != dim_text:
            raise ValueError(
                f"projection='none' needs triple vectors of width {dim_text} "
                f"(the query/text dimension), got {triple_vecs.shape[1]}"
            )
        return triple_vecs
    return aligner.project(triple_vecs)


def _load_queries(cfg: Config) -> dict:
    require_artifact(_query_path(cfg), "query")
    with open(_query_path(cfg), encoding="utf-8") as handle:
        payload = json.load(handle)
    return {bug_id: np.asarray(entry["vector"], dtype=float)
            for bug_id, entry in payload.items()}


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #

def stage_kg(cfg: Config, rebuild: bool = False) -> dict:
    """Build (or reuse) the snapshot knowledge graph."""
    path = _kg_path(cfg)
    if os.path.exists(path) and not rebuild:
        print(f"[kg] reusing existing {path} (pass --rebuild-kg to rebuild)")
        return _load_kg(cfg)

    from kg_builder import KnowledgeGraphBuilder

    kg = KnowledgeGraphBuilder(cfg).build()
    stats = kg.get("stats", {})
    print(
        f"[kg] {stats.get('files')} files, {stats.get('entities')} entities, "
        f"{stats.get('relations')} relations -> {path}"
    )
    return kg


def stage_transh(cfg: Config) -> None:
    """Train TransH on the knowledge graph and save the model."""
    from transh import train_transh

    kg = _load_kg(cfg)
    print(f"[transh] training on {len(kg['triples'])} triples, "
          f"{cfg.transh_epochs} epochs ...")
    started = time.time()
    model, vectors = train_transh(kg, cfg)
    model.save(_transh_path(cfg))
    print(
        f"[transh] done in {time.time() - started:.1f}s; "
        f"vectors {vectors.shape} -> {_transh_path(cfg)}"
    )


#: How many report texts axis B hands the encoder per forward pass.
#:
#: ``encode_text`` pads every text in a call to that call's longest member, so
#: the cost is ``batch x longest``, not ``batch x mean``: one call over
#: Eclipse_Platform_UI's 6495 reports padded every one of them to 256 tokens and
#: asked the CPU allocator for 6495 x 256 x 3072 x 4 = 19.0 GiB in the RoBERTa
#: feed-forward intermediate alone -- more than the 16 GiB this box has, so the
#: run died in ``alloc_cpu.cpp``.  (SWT, at 4151 reports, got away with 12.2 GiB
#: against ~9.7 GiB free only by luck of what else was resident.)
#:
#: 256 texts bound the padded batch at 256 x 256 x 3072 x 4 = 0.75 GiB, while
#: staying far above the batch size at which the forward pass stops amortising
#: its per-call overhead.
_ENCODE_BATCH_SIZE = 256


def _codebert_query_vectors(scorer, texts) -> np.ndarray:
    """The ``(n, 768)`` CodeBERT ``[CLS]`` matrix for *texts*, by batched encode.

    Axis B's query vector is the report text's ``[CLS]`` embedding, not the
    reformulator's weighted Word2Vec mean.  Every report is encoded through
    :meth:`CodeBertScorer.encode_text` in chunks of :data:`_ENCODE_BATCH_SIZE`,
    not one text at a time: the encoder pads a call to its longest member, so
    per-report calls would pay the padding cost once per report for no gain.
    The chunking is what keeps that padding to a size the machine can hold (see
    :data:`_ENCODE_BATCH_SIZE`); the chunks are concatenated in input order.

    An unavailable scorer raises ``RuntimeError`` **before any encoding work**
    (and so before ``stage_query`` writes a file): axis B exists to compare the
    CodeBERT vector against Word2Vec, so a silent Word2Vec fallback would
    publish a row that misreports the comparison.
    """
    if not getattr(scorer, "available", False):
        raise RuntimeError(
            "the CodeBERT query-vector path (qvec='codebert') needs the "
            f"CodeBERT scorer, but it is unavailable (model "
            f"{getattr(scorer, 'model_name', '?')!r}); refusing to fall back "
            "to Word2Vec"
        )
    texts = list(texts)
    if not texts:
        # No reports to encode; the caller writes an empty payload and never
        # reads this matrix's width.
        return np.zeros((0, 0), dtype=float)
    chunks = [
        scorer.encode_text(texts[i:i + _ENCODE_BATCH_SIZE])
        for i in range(0, len(texts), _ENCODE_BATCH_SIZE)
    ]
    return np.asarray(np.vstack(chunks), dtype=float)


def stage_query(cfg: Config) -> None:
    """Reformulate every report into weighted terms + a query vector.

    Under the default ``cfg.qvec == "w2v"`` the vector is the reformulator's
    weighted Word2Vec mean, exactly as before.  Under ``qvec == "codebert"``
    (axis B) the vector is instead the CodeBERT ``[CLS]`` of the report text
    (summary + description, the same text :meth:`QueryReformulator._text`
    builds), encoded in chunks of :data:`_ENCODE_BATCH_SIZE`; ``terms`` are
    still recorded in both cases.  An unavailable CodeBERT scorer makes the
    CodeBERT path raise ``RuntimeError`` before anything is encoded or written.
    """
    from query_reformulator import CodeBertScorer, QueryReformulator

    kg = _load_kg(cfg)
    w2v = word2vec_model(cfg, kg)
    device = _device()
    scorer = CodeBertScorer(cfg.codebert_model, device,
                            revision=cfg.codebert_revision)
    print(f"[query] CodeBERT available: {scorer.available} (device={device})")

    reformulator = QueryReformulator(cfg, w2v, codebert_scorer=scorer)
    reports = load_reports(cfg)

    # Axis B: encode every report's text up front, in chunks sized to fit the
    # padded batch in RAM.  The raise on an unavailable scorer therefore happens
    # before the report loop (and before any file is written).
    codebert_vectors = None
    if cfg.qvec == "codebert":
        codebert_vectors = _codebert_query_vectors(
            scorer, [QueryReformulator._text(report) for report in reports]
        )

    payload: dict[str, dict] = {}
    zero = 0
    for i, report in enumerate(reports, 1):
        out = reformulator.reformulate(report)
        if codebert_vectors is None:
            vector = np.asarray(out["vector"], dtype=float)
        else:
            vector = np.asarray(codebert_vectors[i - 1], dtype=float)
        if not np.any(vector):
            zero += 1
        payload[report["bug_id"]] = {
            "terms": [[term, float(weight)] for term, weight in out["terms"]],
            "vector": vector.tolist(),
        }
        if i % 50 == 0:
            print(f"[query] {i}/{len(reports)} reports")

    os.makedirs(cfg.cache_dir, exist_ok=True)
    with open(_query_path(cfg), "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    print(f"[query] {len(payload)} reports ({zero} with a zero vector) -> "
          f"{_query_path(cfg)}")

def _triples_by_method(kg):
    """Map ``method_id -> [triple_index, ...]`` for the ground-truth builder."""
    triples_by_method: dict[int, list[int]] = {}
    for j, triple in enumerate(kg["triples"]):
        head, tail = int(triple[0]), int(triple[2])
        triples_by_method.setdefault(head, []).append(j)
        if tail != head:
            triples_by_method.setdefault(tail, []).append(j)
    return triples_by_method


def entity_only_kg(kg: dict) -> dict:
    """The entity-only knowledge graph of the nRI control (``f_nri_entities``).

    Every :class:`Method` node becomes its own isolated triple ``(m, "entity",
    m)`` and every structural triple is dropped, so the localizer scores a
    method from its own entity vector alone: no ``hasMethod``/``hasVariable``
    neighbour evidence, no ``MethodCall``/``Extend`` relation, and no relation
    hyperplane geometry.

    Node ids are untouched, so a method id, a ground-truth id and the ground-truth
    builder's ``entity_only->triple`` map all agree with the full graph's.  The
    ``"entity"`` relation name is never a real relation of the schema, so it
    cannot collide with one.  *kg* is not mutated.
    """
    method_ids = [int(n["id"]) for n in kg["nodes"] if n.get("type") == "Method"]
    out = dict(kg)
    out["triples"] = [[m, "entity", m] for m in method_ids]
    return out


def _sample_negatives(rng, n_triples, positive_set, k):
    """Sample ``k`` triple indices that are not in *positive_set* (seeded)."""
    available = n_triples - len(positive_set)
    if available <= 0:
        raise ValueError("no negative triples available for this report")
    k = min(k, available)
    out: list[int] = []
    while len(out) < k:
        draw = rng.integers(0, n_triples, size=max(4 * k, 64))
        for index in draw:
            j = int(index)
            if j in positive_set:
                continue
            out.append(j)
            if len(out) >= k:
                break
    return np.asarray(sorted(out), dtype="int64")


def build_alignment_dataset(cfg, kg, ground_truth):
    """Return ``(bug_ids, query_vecs, pos_idx, neg_idx)`` for training ``W``.

    Positives: all triples whose head or tail is any of the report's ground-truth
    method ids (decision R15).  Negatives: ``cfg.align_neg`` triples drawn with
    a seeded RNG from the triples that are not positives for that report.
    Reports with no ground truth, no query vector, or no positive triple are
    skipped (their ids are not returned).
    """
    queries = _load_queries(cfg)
    triples_by_method = _triples_by_method(kg)
    n_triples = len(kg["triples"])
    rng = np.random.default_rng(cfg.seed)

    bug_ids: list[str] = []
    query_vecs: list[np.ndarray] = []
    pos_idx: list[np.ndarray] = []
    neg_idx: list[np.ndarray] = []
    skipped_no_pos = 0

    for bug_id, relevant in ground_truth.items():
        if not relevant:
            continue
        q = queries.get(bug_id)
        if q is None:
            continue
        indices: list[int] = []
        for method_id in relevant:
            indices.extend(triples_by_method.get(int(method_id), ()))
        if not indices:
            skipped_no_pos += 1
            continue
        positives = np.unique(np.asarray(indices, dtype="int64"))
        bug_ids.append(bug_id)
        query_vecs.append(q)
        pos_idx.append(positives)
        neg_idx.append(
            _sample_negatives(rng, n_triples, set(int(i) for i in positives),
                              cfg.align_neg)
        )

    if skipped_no_pos:
        print(f"[align] {skipped_no_pos} reports skipped (no triple touches "
              f"their ground-truth methods)")
    return bug_ids, query_vecs, pos_idx, neg_idx


def stage_align(cfg: Config, rebuild_gt: bool = False) -> None:
    """Train the cross-modal projection ``W`` and save it."""
    from alignment import train_alignment
    from transh import TransH

    kg = _load_kg(cfg)
    transh_model = TransH.load(require_artifact(_transh_path(cfg), "transh"), device="cpu")
    reports = load_reports(cfg)
    ground_truth, gt_stats = load_ground_truth(cfg, reports, kg, rebuild=rebuild_gt)

    # Axis F, the entity-only control (``rel_info="entities"``): ``W`` is trained
    # on an entity-only graph and the ground-truth builder must resolve methods
    # against the *same* graph, or it would place positives on triple indices the
    # entity-only vectors do not have.
    rel_mode = getattr(cfg, "rel_info", "on")
    if rel_mode == "entities":
        print("[align] entity-only graph (nRI control): one self-loop per Method; "
              "W trains on each method's own entity vector")
        kg = entity_only_kg(kg)
        ground_truth, gt_stats = load_ground_truth(cfg, reports, kg,
                                                   rebuild=rebuild_gt)

    # Axis G (held-out protocol): ``W`` must see only the chronologically first
    # ``w_train_frac`` of the reports.  Restricting the ``ground_truth`` mapping
    # is the whole filter -- :func:`build_alignment_dataset` iterates its items,
    # so its positive construction and negative sampling are untouched.
    if cfg.w_train_frac < 1.0:
        train_ids, test_ids = held_out_report_ids(reports, cfg.w_train_frac)
        ground_truth = {
            bug_id: relevant for bug_id, relevant in ground_truth.items()
            if bug_id in train_ids
        }
        print(f"[align] held-out protocol (w_train_frac={cfg.w_train_frac:g}): "
              f"{len(train_ids)} train / {len(test_ids)} test reports; "
              f"training W on {len(ground_truth)} reports with ground truth")

    triples, triple_vecs = _triples_and_vectors(
        kg, transh_model, rel_mode=rel_mode
    )
    bug_ids, query_vecs, pos_idx, neg_idx = build_alignment_dataset(
        cfg, kg, ground_truth
    )
    print(f"[align] {len(bug_ids)} reports with positives; "
          f"triple vectors {triple_vecs.shape}; GT stats {gt_stats}")

    started = time.time()
    model, losses = train_alignment(
        np.asarray(query_vecs, dtype="float32"),
        pos_idx,
        neg_idx,
        triple_vecs,
        cfg,
        device=_device(),
    )
    os.makedirs(os.path.dirname(_align_path(cfg)), exist_ok=True)
    model.save(_align_path(cfg))
    if losses:
        print(f"[align] final epoch loss {losses[-1]:.4f}")
    print(f"[align] trained in {time.time() - started:.1f}s -> {_align_path(cfg)}")


def _basename(path: str) -> str:
    """Lower-cased basename of a path, slash-normalised (dataset vs graph prefixes)."""
    return str(path or "").replace("\\", "/").rsplit("/", 1)[-1].strip().lower()


def _report_file_basenames(report) -> set[str]:
    """Basenames of the files a report touches (from its ``files`` column)."""
    files = report.get("files", "")
    if isinstance(files, str):
        parts = files.split("\n")
    else:
        parts = list(files or [])
    return {b for b in (_basename(p) for p in parts) if b}


def restrict_ranking(ranking, method_basenames, report) -> list:
    """Keep only ranked method ids whose basename is in the report's file set.

    *ranking* is ``[(method_id, score), ...]`` descending; *method_basenames*
    maps ``method_id -> file basename``.  Order among survivors is preserved.
    When the report has no file set (or no survivor) the full ranking is
    returned unchanged, so a report is never left with an empty candidate list.
    """
    wanted = _report_file_basenames(report)
    if not wanted:
        return list(ranking)
    kept = [
        item for item in ranking
        if method_basenames.get(int(item[0])) in wanted
    ]
    return kept or list(ranking)


def stage_eval(cfg: Config, rebuild_gt: bool = False) -> dict:
    """Rank methods for every report with ground truth and print the metrics."""
    from alignment import CrossModalAligner
    from localizer import Localizer
    from transh import TransH
    from evaluate import evaluate

    kg = _load_kg(cfg)
    transh_model = TransH.load(require_artifact(_transh_path(cfg), "transh"), device="cpu")
    # Axis C (``projection="none"``) scores raw triple vectors, so it must not
    # require a trained alignment artifact: load the aligner only when the
    # learned projection actually consumes it.
    aligner = None
    if cfg.projection == "learned":
        aligner = CrossModalAligner.load(
            require_artifact(_align_path(cfg), "align"), device=_device()
        )
    queries = _load_queries(cfg)
    reports = load_reports(cfg)
    # Axis F, the entity-only control: the graph the localizer ranks over must be
    # the same entity-only graph ``W`` was trained on (see ``stage_align``).
    rel_mode = getattr(cfg, "rel_info", "on")
    if rel_mode == "entities":
        kg = entity_only_kg(kg)
        print("[eval] entity-only graph (nRI control): each method scores from "
              "its own entity vector, no relations")
    ground_truth, gt_stats = load_ground_truth(cfg, reports, kg, rebuild=rebuild_gt)

    triples, triple_vecs = _triples_and_vectors(
        kg, transh_model, rel_mode=rel_mode
    )
    projected = projected_matrix(cfg, triple_vecs, aligner)

    # Axis H: give the method's own entity its own additive term.  The vectors
    # come from the same TransH model as the triple vectors and are projected by
    # the same ``W`` (or scored raw under ``projection="none"``), so the term is
    # strictly comparable with the triple-mean it is added to.  ``0.0`` (the
    # default) skips all of this and the frozen score is unchanged.
    entity_vectors = None
    if getattr(cfg, "agg_entity", 0.0) != 0.0:
        entity_ids = [int(n["id"]) for n in kg["nodes"]
                      if n.get("type") == "Method"]
        entity_vectors = projected_matrix(
            cfg, transh_model.entity_vectors(entity_ids), aligner
        )
    localizer = Localizer(kg, cfg, entity_vectors=entity_vectors)
    restrict = bool(getattr(cfg, "restrict_candidates", True))
    # basename per Method node, for bug-file-scoped candidate restriction
    method_basenames = {
        int(node["id"]): _basename(node.get("file"))
        for node in kg["nodes"]
        if node.get("type") == "Method"
    }
    reports_by_id = {report["bug_id"]: report for report in reports}

    # Axis G (held-out protocol): score *only* the held-out reports, so no
    # evaluated pair was ever seen by ``W``.  ``gt_stats`` still describes the
    # whole dataset (it is a property of the ground-truth cache, not of this
    # run); the metrics' ``n`` naturally becomes the held-out count.
    held_out: set[str] | None = None
    if cfg.w_train_frac < 1.0:
        train_ids, held_out = held_out_report_ids(reports, cfg.w_train_frac)
        print(f"[eval] held-out protocol (w_train_frac={cfg.w_train_frac:g}): "
              f"scoring {len(held_out)} held-out reports, skipping "
              f"{len(train_ids)} training reports")

    rankings: dict[str, list[int]] = {}
    started = time.time()
    # Score the whole dataset in one batched pass: the triple row norms and the
    # dot products are then computed once for all queries instead of once each,
    # which is where nearly all of this stage's time went.
    scored: list[str] = []
    query_rows: list[np.ndarray] = []
    for bug_id, relevant in ground_truth.items():
        if not relevant:
            continue
        if held_out is not None and bug_id not in held_out:
            continue
        q = queries.get(bug_id)
        if q is None:
            continue
        scored.append(bug_id)
        # Keep the stored precision: rounding the query to float32 here moves
        # near-tied methods (~4e-9) and with them the reported MAP/MRR.
        query_rows.append(np.asarray(q).reshape(-1))

    if scored:
        # iter_scores computes the triple row norms once for the whole dataset
        # and hands back one score row at a time, so peak memory stays at one
        # ranking's worth rather than a (n_reports, n_methods) matrix.
        for bug_id, scores in zip(scored, localizer.iter_scores(
            np.stack(query_rows), projected
        )):
            ranking = localizer.rank_from_scores(scores)
            if restrict:
                ranking = restrict_ranking(
                    ranking, method_basenames, reports_by_id.get(bug_id, {})
                )
            rankings[bug_id] = [method_id for method_id, _ in ranking]
    print(f"[eval] scored {len(scored)} reports in {time.time() - started:.1f}s")

    # Restrict the *scored* ground truth to the held-out ids, so ``evaluate``
    # skips the training reports entirely (a skipped report is not counted in
    # ``n``) instead of scoring them as total misses.  ``gt_stats`` still
    # describes the whole dataset: it is a property of the ground-truth cache,
    # not of this run.
    eval_ground_truth = (
        ground_truth if held_out is None
        else {bug_id: relevant for bug_id, relevant in ground_truth.items()
              if bug_id in held_out}
    )
    metrics = evaluate(rankings, eval_ground_truth)
    print(f"[eval] ranked {len(rankings)} reports in {time.time() - started:.1f}s "
          f"(restrict_candidates={restrict})")

    metrics_path = _variant_path(cfg, f"metrics_{cfg.dataset.lower()}.json")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": cfg.dataset,
                "restrict_candidates": restrict,
                "ground_truth_stats": gt_stats,
                "env": environment_fingerprint(cfg),
                **metrics,
            },
            handle,
            indent=2,
        )

    print("")
    print(f"=== MBL_CKG evaluation ({cfg.dataset}; "
          f"restrict_candidates={restrict}) ===")
    for key in ("Top1", "Top5", "Top10", "MAP", "MRR"):
        print(f"{key:<6}: {metrics[key]:.4f}")
    print(f"n     : {metrics['n']}")
    return metrics


# --------------------------------------------------------------------------- #
# Ablation driver (T7)
# --------------------------------------------------------------------------- #

#: Per-axis stage sequence: which stages a variant of this axis needs run.
#: D (max/attention) and C (no projection) only change how the stored vectors are
#: reduced or projected, so both reuse every earlier artifact.  A/B/E change the
#: query vectors, so they must rebuild queries and re-train ``W``; F drops the
#: relation term, which only the alignment and eval stages consume.  G re-trains
#: ``W`` on a held-out subset (align) and scores that subset (eval) -- it does not
#: run query, because query vectors are protocol-independent (see
#: :func:`_query_path`), so G is *align-owning* but not *query-owning*.
_AXIS_STAGES: dict[str, tuple[str, ...]] = {
    "D": ("eval",),
    "C": ("eval",),
    "A": ("query", "align", "eval"),
    "E": ("query", "align", "eval"),
    "B": ("query", "align", "eval"),
    "F": ("align", "eval"),
    "G": ("align", "eval"),
    # Axis H only changes how the stored entity/triple vectors are reduced, so
    # every tag is eval-only and reuses full's queries and ``W``.
    "H": ("eval",),
}

#: Per-tag override of ``_AXIS_STAGES``: the stages *this tag* needs, for a
#: variant that rides on an axis whose other tags need more.  ``a_decay`` only
#: moves the aggregation weights, so it is eval-only exactly like C/D -- it reads
#: the full queries and the protocol's W.  Without the override, ``--tag a_decay``
#: would be routed to axis A (the axis its *letter* names) and recompute the
#: untagged ``queries_<ds>.json`` and ``alignment_<ds>.npz``, overwriting the
#: very artifacts the ablation is measured against.
_TAG_STAGES: dict[str, tuple[str, ...]] = {
    "a_decay": ("eval",),
}

#: Ablation fields a variant may override, used to record ``config_diff``.
#: ``w_train_frac`` is deliberately **absent**: axis G is not an ablation variant
#: of the method but the training protocol every axis can be run under, and it is
#: set by ``--w-train-frac`` on the base config, not by the variant machinery.
_ABLATION_FIELDS = (
    "ablate_query", "qvec", "rel_info", "projection", "aggregation", "attn_tau",
    # The class/package decay weights are not a switch on a *module* like the
    # six above, but they are what ``a_decay`` overrides, so a row that set them
    # must record them (``full`` overrides nothing and stays an empty diff).
    "agg_class", "agg_package",
    # Axis H's two weights: a row that moved either must record it.
    "agg_entity", "agg_direct",
)


class ProtocolMismatchError(ValueError):
    """A variant's training protocol differs from the run's base protocol.

    Subclasses :class:`ValueError`, so the generic ``except ValueError`` the
    ablation driver already uses for a bad axis letter catches it too.
    """


def axis_stages(axis: str) -> tuple[str, ...]:
    """The stages an ``--ablate --axis *axis*`` run must execute, in order."""
    try:
        return _AXIS_STAGES[axis.upper()]
    except KeyError:
        raise ValueError(
            f"unknown ablation axis: {axis!r} (choose from "
            f"{'/'.join(sorted(_AXIS_STAGES))})"
        ) from None


def _tag_stages(tag: str, axis: str) -> tuple[str, ...]:
    """The stages *tag* actually needs: its own footprint, else its axis's.

    See :data:`_TAG_STAGES` — a tag whose letter names a broader axis (the
    decay row on axis A) must not drag that axis's query/align along.
    """
    return _TAG_STAGES.get(tag, axis_stages(axis))


def axis_tags(cfg: Config, axis: str) -> list[str]:
    """The concrete, runnable variant tags of *axis*, in run order.

    ``full`` is never returned (ruling R13): it is the frozen default path, so
    running it through an axis's stages would recompute ``W`` and overwrite the
    plain ``queries_<ds>.json`` / ``alignment_<ds>.npz`` / ``metrics_<ds>.json``
    the ablation is measured against.  The ``d_attn<tau>`` family is likewise a
    placeholder (ruling R14): axis D runs its declared ``d_max`` plus the single
    fixed-τ row from the spec (:func:`config.attn_tag`), and any other τ is the
    operator's explicit ``--tag`` sweep.

    Tags are then ordered so **every eval-only tag comes last** (keeping the
    declared order within each group): an eval-only tag such as ``a_decay`` reads
    the shared full queries/alignment, so running it after the tags that write
    them means a single ``--axis A`` pass builds them once and the decay row
    simply reuses them.
    """
    axis = axis.upper()
    tags = [
        tag for tag in AXES[axis]
        if tag != "full" and "<tau>" not in tag
    ]
    if axis == "D":
        tags.append(attn_tag(cfg.attn_tau))
    # Stable partition: eval-only tags last (a no-op on an eval-only axis, where
    # every tag already is one).
    return (
        [tag for tag in tags if _tag_stages(tag, axis) != ("eval",)]
        + [tag for tag in tags if _tag_stages(tag, axis) == ("eval",)]
    )


def config_diff(tag: str, base: Config) -> dict:
    """The ablation switches *tag* overrides relative to *base*.

    ``tag == "full"`` selects no switch, so the diff is empty.
    """
    if tag == "full":
        return {}
    variant = variant_config(tag, base)
    return {
        name: getattr(variant, name)
        for name in _ABLATION_FIELDS
        if getattr(variant, name) != getattr(base, name)
    }


def _write_full_baseline(cfg: Config) -> None:
    """Produce the held-out protocol's own untagged metrics, once, if missing.

    Never called at ``w_train_frac == 1.0``: there the untagged metrics *are* the
    frozen ``cache/metrics_<ds>.json`` and recomputing them would overwrite the
    very baseline the ablation is measured against (ruling R13), so
    :func:`_full_metrics` keeps reading that file instead.

    Under the held-out protocol the untagged file lives at
    ``cache/h<frac>/metrics_<ds>.json``, a path the frozen
    ``cache/metrics_<ds>.json`` is **physically unable to reach**:
    :func:`config.protocol_dir` puts it in a subdirectory, and every path helper
    that writes an alignment or metrics artifact routes through
    :func:`config.artifact_path`.  Running the untagged align + eval at that frac
    is therefore safe — it writes only ``h<frac>/`` and cannot clobber a frozen
    artifact.  ``stage_query`` is still not run: queries are protocol-independent
    and shared (see :func:`_query_path`).
    """
    base = variant_config("full", cfg)
    print(f"[ablate] held-out baseline missing at "
          f"{_variant_path(cfg, f'metrics_{cfg.dataset.lower()}.json')}; "
          f"producing it once with untagged align + eval")
    stage_align(base, rebuild_gt=False)
    stage_eval(base, rebuild_gt=False)


def _full_metrics(cfg: Config) -> dict:
    """The active protocol's untagged metrics, **never the frozen file's clone**.

    Under the default protocol (``w_train_frac == 1.0``) this reads the frozen
    ``cache/metrics_<ds>.json``: recomputing it would re-run the query/align/eval
    stages under the untagged configuration and overwrite the very artifacts the
    ablation compares against (ruling R13).

    Under the held-out protocol it reads ``cache/h<frac>/metrics_<ds>.json``, and
    produces that file with one untagged align + eval if it does not exist yet —
    safe for the reason spelled out in :func:`_write_full_baseline`.
    """
    path = _variant_path(cfg, f"metrics_{cfg.dataset.lower()}.json")
    # A staged driver (``--stage eval``) that has already produced the untagged
    # metrics leaves them on disk; only fill the held-out baseline in when it is
    # actually missing, so the pre-existing artifact is reused rather than
    # recomputed (and, at the default protocol, so the frozen file is read).
    if not os.path.exists(path) and protocol_dir(cfg) is not None:
        _write_full_baseline(cfg)
    require_artifact(path, "eval")
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    return {
        key: payload[key]
        for key in ("Top1", "Top5", "Top10", "MAP", "MRR", "n")
        if key in payload
    }


def run_axis(cfg: Config, axis: str, tag: str | None = None,
             rebuild_gt: bool = False) -> dict:
    """Run one axis's variants and return ``{tag: metrics}``.

    Each variant goes through exactly :func:`axis_stages` with the artifact paths
    its tag implies, so no two variants share a cache file and none of them touches
    the untagged default.  A single *tag* may be given instead of the axis's batch
    (this is how the τ sweep is run).  The first stage that raises aborts the run
    with its own traceback.

    There is **no resume**: ``stage_query``, ``stage_align`` and ``stage_eval``
    always re-run from scratch (only ``stage_kg`` and the Word2Vec cache reuse an
    existing artifact), so retrying an aborted axis re-pays its query and align
    cost.  Artifacts already written by earlier stages are left in place.

    The returned mapping always carries the ``full`` baseline row first, read back
    from the default path's cached metrics (never recomputed — ruling R13).

    Every row of one summary must come from **one** protocol: the ``full`` row is
    read at the *base* config's namespace (``cache/h<frac>/``), so a variant whose
    own tag pins ``w_train_frac`` elsewhere would compare two protocols in a
    single file — and at the default frac would write that mixture over the frozen
    ``cache/ablation_<ds>.json``.  A tag whose variant disagrees with the base is
    therefore refused before any stage runs (:class:`ProtocolMismatchError`).
    """
    axis = axis.upper()
    stages = axis_stages(axis)
    if tag is not None:
        # A tag from the ``d_attn<tau>`` family carries its τ, so it is concrete
        # even though it is not listed in ``AXES``; every other tag must belong
        # to the axis being run, so a typo cannot silently mislabel the summary.
        if not tag.startswith("d_attn") and TAGS.get(tag) != axis:
            raise ValueError(f"tag {tag!r} is not a variant of axis {axis!r}")
        tags = [tag]
    else:
        tags = axis_tags(cfg, axis)

    for tag in tags:
        pinned = variant_config(tag, cfg).w_train_frac
        if pinned != cfg.w_train_frac:
            raise ProtocolMismatchError(
                f"variant {tag!r} pins w_train_frac={pinned:g} but this run's "
                f"base protocol is w_train_frac={cfg.w_train_frac:g}: the "
                f"summary's rows would come from two different protocols. Run "
                f"this axis at --w-train-frac {pinned:g}, or run the protocol at "
                f"{cfg.w_train_frac:g} through an axis whose variants do not "
                f"pin it (--axis A ...)"
            )

    results: dict[str, dict] = {}
    for tag in tags:
        variant = variant_config(tag, cfg)
        metrics: dict = {}
        # A tag's own footprint may be narrower than its axis's (``a_decay`` is
        # eval-only); see ``_TAG_STAGES``.
        for stage in _tag_stages(tag, axis):
            print(f"[ablate] axis {axis} variant {tag}: stage {stage}")
            if stage == "query":
                stage_query(variant)
            elif stage == "align":
                stage_align(variant, rebuild_gt=rebuild_gt)
            else:  # "eval" - axis_stages yields nothing else
                metrics = stage_eval(variant, rebuild_gt=rebuild_gt)
        results[tag] = metrics
    return {"full": _full_metrics(cfg), **results}


def write_ablation_summary(cfg: Config, results: dict) -> str:
    """Write ``cache/ablation_<ds>.json`` for *results* and return its path.

    The file is **not** variant-suffixed: it is keyed by dataset and collects
    every variant's row, so the renderer globs one file per dataset.  It does
    follow the *protocol* namespace, though: a held-out run writes
    ``cache/h<frac>/ablation_<ds>.json``, so the two protocols keep two complete
    summaries side by side (the renderer then sees one file per dataset per
    protocol).  Each row carries the variant's metrics plus the axis it belongs
    to and the switch overrides that produced it (:func:`config_diff`).  An
    existing file's other rows are kept, so running one axis per process (the
    operator's checklist) accumulates a complete summary rather than overwriting
    the previous axis's.
    """
    path = artifact_path(cfg, f"ablation_{cfg.dataset.lower()}.json")
    variants: dict[str, dict] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            variants = json.load(handle).get("variants", {})

    for tag, metrics in results.items():
        row = dict(metrics)
        axis = TAGS.get(tag)
        if axis is None:
            # ``full`` is the shared baseline; a ``d_attn<tau>`` tag is the
            # attention family, which axis D owns.
            axis = "D" if tag.startswith("d_attn") else "A"
        row["axis"] = axis
        row["config_diff"] = config_diff(tag, cfg)
        variants[tag] = row

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "dataset": cfg.dataset,
                "restrict_candidates": bool(
                    getattr(cfg, "restrict_candidates", True)
                ),
                "variants": variants,
            },
            handle,
            indent=2,
        )
    print(f"[ablate] wrote {path}")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _run_ablation(cfg: Config, args) -> int:
    """Drive one ablation axis (or a single ``--tag``) and write the summary."""
    if args.tag:
        # A single tag names its own axis: ``TAGS`` for the declared variants,
        # and axis D for the ``d_attn<tau>`` family (which carries its τ).
        axis = TAGS.get(args.tag) or (
            "D" if args.tag.startswith("d_attn") else None
        )
        if axis is None:
            raise SystemExit(f"unknown ablation tag: {args.tag!r}")
        if args.axis and args.axis.lower() not in ("all", axis.lower()):
            raise SystemExit(
                f"--tag {args.tag!r} belongs to axis {axis}, not {args.axis!r}"
            )
        axes = [axis]
    elif args.axis and args.axis.lower() == "all":
        axes = sorted(AXES)
    elif args.axis:
        axes = [args.axis.upper()]
    else:
        raise SystemExit("--ablate needs --axis (a letter or 'all') or --tag")

    for axis in axes:
        try:
            axis_stages(axis)
            results = run_axis(cfg, axis, tag=args.tag,
                               rebuild_gt=args.rebuild_gt)
        except ValueError as exc:
            # A typo'd axis letter, a tag that belongs to a different axis, or a
            # variant whose pinned protocol disagrees with --w-train-frac: all
            # are operator errors, so print the message instead of a traceback.
            raise SystemExit(str(exc)) from None
        write_ablation_summary(cfg, results)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--stage",
        choices=STAGES,
        default=None,
        help="pipeline stage to run (or 'all' for the full pipeline); "
             "required unless --ablate is given",
    )
    parser.add_argument(
        "--ablate",
        action="store_true",
        help="run one ablation axis (or a single --tag) instead of a stage",
    )
    parser.add_argument(
        "--axis", default=None,
        help="ablation axis letter, or 'all' for every axis",
    )
    parser.add_argument(
        "--tag", default=None,
        help="a single ablation variant tag, e.g. d_attn0.3 (default: the "
             "whole axis)",
    )
    parser.add_argument(
        "--rebuild-gt",
        action="store_true",
        help="recompute the ground-truth map instead of using cache/gt_<ds>.json",
    )
    parser.add_argument(
        "--w-train-frac",
        type=float,
        default=1.0,
        metavar="F",
        help="held-out protocol: train the projection W on the chronologically "
             "first fraction F of the reports and evaluate on the rest "
             "(default: 1.0, the frozen all-data path); F must be in (0, 1]",
    )
    parser.add_argument(
        "--rebuild-kg",
        action="store_true",
        help="rebuild the knowledge graph instead of reusing cache/kg_<ds>.json",
    )
    parser.add_argument(
        "--all-candidates",
        action="store_true",
        help="rank over every method instead of only the bug's own files",
    )
    parser.add_argument(
        "--dataset", default=Config.dataset,
        help="dataset name (default: AspectJ)",
    )
    args = parser.parse_args(argv)

    # ``--ablate`` is additive: the single-stage path below keeps its own
    # requirement.  Neither mode runs by default, so a bare ``run.py`` errors out
    # instead of silently launching the full pipeline.
    if not args.ablate and args.stage is None:
        parser.error("--stage is required unless --ablate is given")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = Config(dataset=args.dataset)
    if args.all_candidates:
        cfg.restrict_candidates = False
    # Axis G's protocol switch, applied to the base config before any axis runs,
    # so ``--ablate --axis A --w-train-frac 0.7`` runs axis A's variants under the
    # held-out protocol (and its artifacts land under ``cache/h0.7/``).  The same
    # rule as the ``Config`` field: (0, 1] only.
    if not 0 < args.w_train_frac <= 1:
        parser.error(
            f"--w-train-frac must be in (0, 1], got {args.w_train_frac!r}"
        )
    cfg.w_train_frac = args.w_train_frac

    if args.ablate:
        return _run_ablation(cfg, args)

    runs = {
        "kg": lambda: stage_kg(cfg, rebuild=args.rebuild_kg),
        "transh": lambda: stage_transh(cfg),
        "query": lambda: stage_query(cfg),
        "align": lambda: stage_align(cfg, rebuild_gt=args.rebuild_gt),
        "eval": lambda: stage_eval(cfg, rebuild_gt=args.rebuild_gt),
    }

    order = list(runs) if args.stage == "all" else [args.stage]
    for stage in order:
        started = time.time()
        print(f"--- stage {stage} " + "-" * 40)
        runs[stage]()
        print(f"--- stage {stage} wall-clock {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
