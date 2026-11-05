"""Render ``cache/ablation_<ds>.json`` into the paper's markdown tables.

``render`` and ``render_tau_curve`` are pure string building: they take the
already-loaded summary payloads and return markdown, with **no I/O at all**, so
they are trivially testable and cannot rewrite a cache file.  ``main`` is the
only writer: it globs the per-dataset summaries, prints the tables and writes
one markdown file per protocol.

Each **protocol** gets its own file, because a held-out run keeps a complete,
separate set of rows under ``cache/h<frac>/`` — one markdown file per protocol
means the two sets can never overwrite each other and either can be pasted into
the paper on its own.

Usage::

    .venv/Scripts/python.exe render_ablation.py
"""

from __future__ import annotations

import glob
import json
import os

from config import ALL_TAGS, _ATTN_PREFIX

#: Metric columns of the variant table, in paper order.
METRICS = ("Top1", "Top5", "Top10", "MAP", "MRR")

#: The cache root holding one subdirectory per non-default protocol.
CACHE_DIR = "cache"

#: Where ``main`` writes the rendered tables (the only files it creates).
DOCS_DIR = "docs"
OUTPUT_PATH = os.path.join(DOCS_DIR, "ablation-tables.md")

#: The τ sweep's own table (AspectJ mean→attn→max curve).
TAU_METRICS = ("Top1", "MAP", "MRR")



def _fmt(value) -> str:
    """Format one metric cell; non-numeric values pass through as text."""
    if isinstance(value, float):
        return f"{value:.4f}"
    return "" if value is None else str(value)


def _dataset_order(ablation: dict) -> list[str]:
    """Datasets in the summary, preferring the paper's AspectJ → SWT → UI order."""
    preferred = ("AspectJ", "SWT", "Eclipse_Platform_UI")
    names = list(ablation)
    ranked = [name for name in preferred if name in names]
    ranked += [name for name in names if name not in ranked]
    return ranked


def render(ablation: dict) -> str:
    """One markdown table: a row per variant, a column per dataset × metric.

    *ablation* maps ``dataset -> {"dataset", "variants": {tag: metric_row}}``
    (the ``cache/ablation_<ds>.json`` payload).  A variant's axis sits in the
    ``axis`` column, so a row is self-describing when pasted into a paper.
    """
    datasets = _dataset_order(ablation)

    header = ["variant", "axis"] + [
        f"{dataset} {metric}" for dataset in datasets for metric in METRICS
    ]

    # Global variant order: the ``full`` baseline first (it is every other row's
    # reference, and ``ALL_TAGS`` excludes it), then axis order, then declared
    # order, then anything else (a row from a hand-edited or partial summary) in
    # sorted order.  A summary without a ``full`` row simply omits it.
    present = {
        tag for dataset in datasets for tag in ablation[dataset]["variants"]
    }
    baseline = ["full"] if "full" in present else []
    known = [tag for tag in ALL_TAGS if tag in present]
    others = sorted(tag for tag in present if tag not in ALL_TAGS and tag != "full")
    tags = baseline + known + others

    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    for tag in tags:
        first = ablation[datasets[0]]["variants"].get(tag, {})
        axis = first.get("axis", "")
        row = [tag, axis]
        for dataset in datasets:
            metrics = ablation[dataset]["variants"].get(tag, {})
            row += [_fmt(metrics.get(metric)) for metric in METRICS]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def render_tau_curve(curves: dict) -> str:
    """One markdown table per dataset: the τ sweep, rows ascending by τ.

    *curves* maps ``dataset -> {tau: metric_row}``.  Each τ is rendered as its
    own delimited cell (``| 0.1 |``), so the tau column can never be confused
    with a metric cell that happens to contain the same digits.
    """
    blocks: list[str] = []
    for dataset in _dataset_order(curves):
        dataset_curves = curves[dataset]
        header = ["tau"] + [f"{metric}" for metric in TAU_METRICS]
        lines = [f"### {dataset} tau sweep", "",
                 "| " + " | ".join(header) + " |",
                 "| " + " | ".join("---" for _ in header) + " |"]
        for tau in sorted(dataset_curves):
            metrics = dataset_curves[tau]
            row = [f"{float(tau):g}"]
            row += [_fmt(metrics.get(metric)) for metric in TAU_METRICS]
            lines.append("| " + " | ".join(row) + " |")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


#: Cache subdirectories that are **not** a protocol namespace.  ``cache/h<frac>/``
#: holds a held-out protocol's complete result set (``config.protocol_dir``), so
#: every other subdirectory is treated as infra rather than a protocol.
_NON_PROTOCOL_DIRS = {"repos"}


def summaries_by_protocol(cache_dir: str | None = None) -> dict[str, dict]:
    """Every ablation summary under *cache_dir*, grouped by protocol.

    Returns ``{protocol: {dataset: payload}}`` where *protocol* is ``"default"``
    for the summaries directly under *cache_dir* and the subdirectory's name
    (``"h0.7"``) for a held-out protocol's set.  The two protocols are kept
    apart because their datasets collide by name (both have an ``AspectJ``
    summary) and their rows are **not** comparable: a held-out row was scored on
    the test split only, with a ``W`` that never saw it.

    The glob is recursive, so unlike the old flat ``cache/ablation_*.json`` it
    does see ``cache/h0.7/``.  A protocol directory with no summaries yet is
    simply absent from the result rather than an empty table.

    *cache_dir* defaults to :data:`CACHE_DIR`, resolved at **call** time (not
    bound into the signature), so overriding the module attribute — as the tests
    do — actually redirects the glob.
    """
    if cache_dir is None:
        cache_dir = CACHE_DIR
    protocols: dict[str, dict] = {}
    for path in sorted(glob.glob(
        os.path.join(cache_dir, "**", "ablation_*.json"), recursive=True
    )):
        parent = os.path.relpath(os.path.dirname(path), cache_dir)
        if parent in _NON_PROTOCOL_DIRS:
            continue
        protocol = "default" if parent == "." else parent
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        protocols.setdefault(protocol, {})[payload["dataset"]] = payload
    return protocols


def output_path(protocol: str) -> str:
    """The markdown file a protocol's tables are written to.

    ``default`` keeps the paper's original ``docs/ablation-tables.md``; a
    non-default protocol gets the suffix before the extension, so
    ``h0.7`` renders to ``docs/ablation-tables-h0.7.md`` and can never overwrite
    the default-protocol tables.
    """
    stem, ext = os.path.splitext(OUTPUT_PATH)
    return OUTPUT_PATH if protocol == "default" else f"{stem}-{protocol}{ext}"



def _tau_curves(ablation: dict) -> dict:
    """The ``d_attn<τ>`` rows of *ablation*, re-keyed by their float τ."""
    curves: dict[str, dict] = {}
    for dataset, payload in ablation.items():
        rows: dict[float, dict] = {}
        for tag, entry in payload["variants"].items():
            if not tag.startswith(_ATTN_PREFIX):
                continue
            try:
                tau = float(tag[len(_ATTN_PREFIX):])
            except ValueError:
                continue
            rows[tau] = {metric: entry.get(metric) for metric in TAU_METRICS}
        if rows:
            curves[dataset] = rows
    return curves


def main(argv=None) -> int:
    """Render every cached protocol: print the tables and write one file each.

    The file's *content* is only ever :func:`render` plus the τ table, so the
    default protocol's ``docs/ablation-tables.md`` is byte-identical to what this
    script has always written; the protocol is named by the filename.  The banner
    naming the protocol goes to stdout only.
    """
    del argv  # no options: the glob is fixed
    protocols = summaries_by_protocol()
    if not protocols:
        print(f"no ablation summaries found under "
              f"{os.path.join(CACHE_DIR, '**', 'ablation_*.json')}")
        return 1

    # ``default`` first when it exists -- it is the frozen paper table -- but a
    # cache holding only held-out protocols must not be indexed for it: the
    # ablation may have been run exclusively under ``--w-train-frac``, in which
    # case there is no ``cache/ablation_<ds>.json`` at the root at all.
    order = ["default"] if "default" in protocols else []
    order += sorted(protocols.keys() - {"default"})
    for protocol in order:
        ablation = protocols[protocol]
        blocks = [render(ablation)]
        curves = _tau_curves(ablation)
        if curves:
            blocks.append(render_tau_curve(curves))
        text = "\n\n".join(blocks)

        path = output_path(protocol)
        print(f"--- protocol {protocol} " + "-" * 40)
        print(text)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        print(f"\nwrote {path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
