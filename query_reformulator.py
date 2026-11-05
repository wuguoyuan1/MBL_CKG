"""Five-step query reformulation with CodeBERT candidate scoring.

Turns a raw defect report into (a) a weighted term list and (b) a query vector,
following the MBL_CKG paper (Section 4.2):

1. segment the report (natural-language vs. code vs. stack frames),
2. rule-based candidate code-entity recognition (8 kinds),
3. keep code-structure symbols (``.`` ``_`` ``()`` ``:``),
4. identifier splitting / expansion (camelCase, underscores, qualified names,
   call chains, stack frames),
5. weighted query-term combination.

CodeBERT (:class:`CodeBertScorer`) is used as a **frozen encoder** to score
candidate entities against the report context; it is never trained, and it
degrades gracefully (returns zero scores) when it cannot be loaded.  The query
vector is the weighted mean of the Word2Vec vectors of the reformulated terms.
"""

from __future__ import annotations

import logging
import re

import numpy as np

logger = logging.getLogger(__name__)

#: Entity kinds produced by :meth:`QueryReformulator.candidates`.
KINDS = (
    "file",
    "class",
    "method",
    "variable",
    "parameter",
    "package",
    "exception",
    "stack",
)

#: Base weight of each candidate kind (paper step 5).  Natural-language terms
#: get :data:`NL_WEIGHT`.
KIND_WEIGHTS = {
    "stack": 3.0,
    "file": 3.0,
    "class": 2.0,
    "method": 2.0,
    "exception": 2.0,
    "package": 1.0,
    "parameter": 1.0,
    "variable": 1.0,
}
NL_WEIGHT = 0.5

# --- regexes -----------------------------------------------------------------

#: ``<File>.java:<n>`` — matches both a bare frame and the
#: ``at <qual>.<m>(<File>.java:<n>)`` form (the surrounding ``at ...`` and
#: parentheses are skipped by ``finditer``).  Deliberately unambiguous: an
#: earlier ``(?:at\s+)?[\w.$]*?\(?([\w.-]+\.java):(\d+)\)?`` had catastrophic
#: backtracking on long dotted word runs (a realistic stack trace), e.g. ~68 s
#: for ``"a." * 1600``; this anchored form is linear (~0 s).
_STACK_RE = re.compile(r"([\w-]+\.java):(\d+)")
_FILE_RE = re.compile(r"\b[\w-]+\.(?:java|xml|properties)\b")
_CALL_CHAIN_RE = re.compile(r"\b(\w+(?:\.\w+)+)\s*\(")
_PACKAGE_RE = re.compile(r"\b[a-z]\w*(?:\.[a-z]\w*){2,}\b")
_CAMEL_RE = re.compile(r"\b[A-Z][a-zA-Z0-9]*\b")
_LOWER_CALL_RE = re.compile(r"\b([a-z]\w*)\s*\(")
_LOWER_CAMEL_RE = re.compile(r"\b[a-z][a-zA-Z0-9]*\b")
_PARAM_RE = re.compile(r"\b[A-Z]\w*\s+([a-z]\w*)\b")

#: Tokens that are never code entities (file extensions, NL glue words).
_NOISE = {"java", "xml", "properties", "true", "false", "null"}

#: A segment counts as ``code`` when it carries any of these code-structure
#: markers; otherwise it is natural language.
_CODE_MARKERS = re.compile(
    r"[(){};=]|::|\.(?:java|xml|properties)\b|\b\w+_\w+\b|\b\w+\.\w+\b|\b\w+\(\w"
)

_CAMEL_SPLIT_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*|[a-z0-9]+")
_SPLIT_RE = re.compile(r"[._\s]+")
_TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_.]*|\d+")


def split_identifier(ident: str) -> list[str]:
    """Split an identifier into its whole form plus camelCase/underscore parts.

    The original identifier is always the first element.  ``ConsoleView`` ->
    ``["ConsoleView", "Console", "View"]``; ``serial_version_uid`` ->
    ``["serial_version_uid", "serial", "version", "uid"]``; a qualified name
    keeps its qualified form too.
    """
    if not ident:
        return []
    out: list[str] = [ident]
    seen = {ident}

    def add(term: str) -> None:
        if term and term not in seen:
            seen.add(term)
            out.append(term)

    for part in _SPLIT_RE.split(ident):
        if not part:
            continue
        add(part)
        pieces = _CAMEL_SPLIT_RE.findall(part)
        if len(pieces) > 1:
            for piece in pieces:
                add(piece)
    return out


def _segment_sentences(text: str) -> list[str]:
    """Split *text* into coarse sentence/line segments."""
    segments: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        segments.extend(s for s in re.split(r"(?<=[.;!?])\s+", line) if s.strip())
    return segments


def segment_report(text: str) -> dict:
    """Segment a defect report into ``nl``, ``stack`` and ``code`` parts.

    ``stack`` is a list of ``(file, line)`` tuples; ``nl`` and ``code`` are the
    segments classified as natural language and code respectively.
    """
    text = text or ""
    stack = [(m.group(1), int(m.group(2))) for m in _STACK_RE.finditer(text)]
    nl: list[str] = []
    code: list[str] = []
    for segment in _segment_sentences(text):
        if _CODE_MARKERS.search(segment):
            code.append(segment)
        else:
            nl.append(segment)
    return {"nl": nl, "stack": stack, "code": code}


# --- CodeBERT scoring --------------------------------------------------------

_WARNED_UNAVAILABLE = set()

#: Truncation length for the (long) report context.
_CONTEXT_MAX_LENGTH = 256
#: Truncation length for a candidate, which is a short identifier/name.
_CANDIDATE_MAX_LENGTH = 64

#: Torch CPU thread count for CodeBERT inference.  Measured optimum on a 20-core
#: box (8 threads: 8.9 context-encodings/s vs 5.8 at 24); the torch default
#: leaves most of the machine idle.
_CPU_THREADS = 8


class CodeBertScorer:
    """Frozen CodeBERT encoder scoring candidates against a report context.

    ``score`` returns the cosine similarity between the ``[CLS]`` embedding of
    *context* and that of each candidate (batched).  If the model cannot be
    loaded (offline, missing weights, incompatible ``transformers``) the
    scorer logs a warning and returns zeros instead of raising (Review Focus
    #5).
    """

    def __init__(self, model_name: str, device: str = "cpu",
                 revision: str | None = None):
        """Load the frozen encoder.

        *revision* is the HF commit hash the weights are pinned to
        (:data:`config.Config.codebert_revision`).  Pinning matters because the
        hub resolves an unpinned ``from_pretrained`` through ``refs/main``, so an
        upstream commit would silently swap the weights under every CodeBERT
        score (the default query weighting *and* axis B's query vectors).  Passed
        through to both the tokenizer and the model, so they cannot disagree.
        """
        self.model_name = model_name
        self.revision = revision
        self.device = device
        self.available = False
        self.tokenizer = None
        self.model = None
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            # CPU inference of this small model scales best around 8 threads
            # (measured on a 20-core box: 8.9 ctx/s at 8 vs 5.8 at 24); the
            # default thread count leaves most of the machine idle.
            if device != "cuda":
                torch.set_num_threads(_CPU_THREADS)

            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, revision=revision)
            self.model = AutoModel.from_pretrained(
                model_name, revision=revision)
            self.model.to(device)
            self.model.eval()
            self.available = True
        except Exception as exc:  # noqa: BLE001 - any load failure degrades
            self._torch = None
            if model_name not in _WARNED_UNAVAILABLE:
                _WARNED_UNAVAILABLE.add(model_name)
                logger.warning(
                    "CodeBERT model %r unavailable (%s: %s); "
                    "candidate scoring disabled.",
                    model_name,
                    type(exc).__name__,
                    exc,
                )

    def _encode(self, texts: list[str], max_length: int):
        """Return the ``[CLS]`` embedding of each text as a tensor.

        ``texts`` is batched with ``max_length`` truncation; padding is masked
        out by the attention mask, so a text's ``[CLS]`` representation does not
        depend on the batch's padding length.
        """
        torch = self._torch
        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            out = self.model(**enc)
        return out.last_hidden_state[:, 0]  # [CLS]

    def encode_text(self, text):
        """Public ``[CLS]`` encoder for the axis-B query vector.

        *text* is a single string (returns the ``(768,)`` ``[CLS]``) or a
        sequence of strings (returns the ``(n, 768)`` batch), truncated at
        :data:`_CONTEXT_MAX_LENGTH`.  Vectors come back as float64 on the CPU so
        they can be stored directly as a query vector.  Axis B
        (``qvec="codebert"``) goes through this wrapper instead of reaching into
        the private :meth:`_encode`.

        Raises ``RuntimeError`` when the encoder could not be loaded: axis B's
        whole point is the CodeBERT vector, so a silent Word2Vec substitution
        would publish a row that misreports the comparison.
        """
        if not self.available:
            raise RuntimeError(
                f"CodeBERT model {self.model_name!r} is unavailable; the "
                "CodeBERT query-vector path (qvec='codebert') cannot run"
            )
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        emb = self._encode(texts, _CONTEXT_MAX_LENGTH)
        vectors = emb.detach().cpu().numpy().astype(np.float64, copy=False)
        return vectors[0] if single else vectors

    def _cls_embeddings(self, context: str, candidates: list[str]):
        """Return ``[context_cls, cand_0_cls, cand_1_cls, ...]`` as a tensor.

        The context and the candidates are tokenized in **separate** batches:
        the context keeps the full :data:`_CONTEXT_MAX_LENGTH`, while the short
        candidate identifiers are padded only to
        :data:`_CANDIDATE_MAX_LENGTH`.  Padding to 256 tokens for every
        candidate wasted ~90% of the compute (a candidate is 5-15 tokens); this
        is semantically identical because padding is masked out by the
        attention mask, so a candidate's ``[CLS]`` vector is the same either
        way.
        """
        torch = self._torch
        ctx = self._encode([context], _CONTEXT_MAX_LENGTH)
        cand = self._encode(list(candidates), _CANDIDATE_MAX_LENGTH)
        return torch.cat([ctx, cand], dim=0)

    def score(self, context: str, candidates: list[str]) -> list[float]:
        """Cosine similarity of each candidate to *context*; zeros if unavailable."""
        if not candidates:
            return []
        if not self.available:
            return [0.0] * len(candidates)
        try:
            torch = self._torch
            emb = self._cls_embeddings(context, list(candidates))
            ctx = emb[0]
            cand = emb[1:]
            sims = torch.nn.functional.cosine_similarity(
                ctx.unsqueeze(0).expand_as(cand), cand, dim=-1
            )
            return [float(x) for x in sims.detach().cpu().tolist()]
        except Exception as exc:  # noqa: BLE001 - scoring failure degrades
            logger.warning("CodeBERT scoring failed (%s); using zero scores.", exc)
            return [0.0] * len(candidates)


# --- reformulator ------------------------------------------------------------

_STOPWORDS = None
_LEMMATIZER = None


def _stopwords() -> set[str]:
    global _STOPWORDS
    if _STOPWORDS is None:
        try:
            from nltk.corpus import stopwords

            _STOPWORDS = set(stopwords.words("english"))
        except Exception:  # noqa: BLE001 - corpus not downloaded
            _STOPWORDS = {
                "a", "an", "the", "is", "are", "was", "were", "be", "been",
                "of", "to", "in", "on", "at", "for", "and", "or", "it", "this",
                "that", "with", "as", "by", "from", "not", "no", "but", "if",
                "then", "when", "while",
            }
    return _STOPWORDS


def _lemma(token: str) -> str:
    """WordNet-lemmatize *token* (paper preprocessing step ①).

    Falls back to the token itself when the ``wordnet`` corpus is absent, so
    preprocessing never raises and never depends on a network download.
    """
    global _LEMMATIZER
    try:
        if _LEMMATIZER is None:
            from nltk.stem import WordNetLemmatizer

            _LEMMATIZER = WordNetLemmatizer()
        return _LEMMATIZER.lemmatize(token)
    except Exception:  # noqa: BLE001 - wordnet corpus not downloaded
        return token


class QueryReformulator:
    """Reformulate a defect report into weighted terms and a query vector."""

    def __init__(self, cfg, w2v, codebert_scorer=None):
        self.cfg = cfg
        self.w2v = w2v
        self.codebert_scorer = codebert_scorer
        wv = getattr(w2v, "wv", None)
        # Accept a (stale) class-with-static-methods ``wv`` as well as the
        # documented instance form.
        if isinstance(wv, type):
            try:
                wv = wv()
            except Exception:  # noqa: BLE001
                wv = None
        self._wv = wv

    # -- helpers -------------------------------------------------------------

    def _known(self, term: str) -> bool:
        if self._wv is None:
            return False
        try:
            return term in self._wv
        except Exception:  # noqa: BLE001
            return False

    def _vector(self, term: str):
        """Return the Word2Vec vector for *term*, or ``None`` if unavailable.

        A vector whose length disagrees with ``w2v.vector_size`` is a corrupt
        or mismatched model: raise rather than silently tiling/truncating it
        (which would fabricate a vector).
        """
        try:
            vec = np.asarray(self._wv[term], dtype=float)
        except Exception:  # noqa: BLE001
            return None
        size = getattr(self.w2v, "vector_size", None)
        if size is not None and vec.shape != (size,):
            raise ValueError(
                f"Word2Vec vector for {term!r} has length {vec.shape[0]}, "
                f"expected vector_size={size}"
            )
        return vec

    @staticmethod
    def _text(report: dict) -> str:
        return "\n".join(
            str(report.get(key) or "") for key in ("summary", "description")
        ).strip()

    # -- step 2: candidate recognition --------------------------------------

    def candidates(
        self, report: dict, mode: str = "rules"
    ) -> list[tuple[str, str]]:
        """Return ``(term, kind)`` candidate code entities, de-duplicated.

        ``mode="rules"`` is the paper's rule-based recognition (8 kinds);
        first matching rule wins for a repeated term, so more specific rules
        (stack, file) take precedence over generic ones (class, variable).

        ``mode="tokens"`` (ablation ``cb_only``) replaces the rules with every
        :data:`_TOKEN_RE` match of the report, lower-cased, dropping stopwords,
        pure digits and :data:`_NOISE` members, all tagged ``"variable"``.
        Lower-casing matters: the query Word2Vec vocabulary is entirely
        lower-case (``CLabel`` -> ``clabel``), so a raw token would be OOV and
        the vector would silently fall back.  No camelCase splitting is done
        here; :meth:`term_weights`/``reformulate`` expand terms later.
        """
        text = self._text(report)
        if mode == "tokens":
            return self._token_candidates(text)
        if mode != "rules":
            raise ValueError(f"unknown candidate mode: {mode!r}")
        seg = segment_report(text)
        found: list[tuple[str, str]] = []
        seen: set[str] = set()
        stop = _stopwords()

        def add(term: str, kind: str) -> None:
            term = (term or "").strip()
            if term and term.lower() not in _NOISE and term not in seen:
                seen.add(term)
                found.append((term, kind))

        # stack frames (kind: stack)
        for file_name, _line in seg["stack"]:
            add(file_name, "stack")
        # filenames (kind: file)
        for m in _FILE_RE.finditer(text):
            add(m.group(0), "file")
        # method-call chains (kind: method)
        for m in _CALL_CHAIN_RE.finditer(text):
            add(m.group(1), "method")
        # fully-qualified packages (kind: package)
        for m in _PACKAGE_RE.finditer(text):
            add(m.group(0), "package")
        # lowercase qualifier of a call chain / dotted name (kind: variable)
        for m in _CALL_CHAIN_RE.finditer(text):
            for component in m.group(1).split(".")[:-1]:
                if component[:1].islower():
                    add(component, "variable")
        # bare ``name(`` invocations: method name, or the parameter a method
        # name is also a declared parameter of (kind: method / parameter)
        params = {
            m.group(1) for m in _PARAM_RE.finditer(text) if m.group(1) not in stop
        }
        for m in _LOWER_CALL_RE.finditer(text):
            term = m.group(1)
            add(term, "parameter" if term in params else "method")
        for term in params:
            add(term, "parameter")
        # CamelCase identifiers: class, or exception when suffixed (kinds above)
        for m in _CAMEL_RE.finditer(text):
            term = m.group(0)
            add(term, "exception" if term.endswith("Exception") else "class")
        # remaining lowerCamel ordinary identifiers (kind: variable)
        for m in _LOWER_CAMEL_RE.finditer(text):
            term = m.group(0)
            if term not in stop:
                add(term, "variable")
        return found

    def _token_candidates(self, text: str) -> list[tuple[str, str]]:
        """Token candidates for ``cb_only`` (see :meth:`candidates`)."""
        stop = _stopwords()
        found: list[tuple[str, str]] = []
        seen: set[str] = set()
        for token in _TOKEN_RE.findall(text):
            term = token.strip("._").lower()
            if not term or term in stop or term.isdigit() or term in _NOISE:
                continue
            if term not in seen:
                seen.add(term)
                found.append((term, "variable"))
        return found

    # -- steps 1 & 3-5: terms + vector ---------------------------------------

    def term_weights(
        self,
        report: dict,
        candidate_terms: list[tuple[str, str]],
        scores: dict[str, float],
    ) -> dict[str, float]:
        """Base weight of each candidate term, before Word2Vec averaging.

        The default/``rule_only`` weight of a candidate is its
        :data:`KIND_WEIGHTS` kind weight scaled by its CodeBERT score;
        ``cb_only`` drops the kind factor and uses the flat weight
        ``1.0 * (1 + score)``.

        Keyed by the *candidate* term, not its expanded parts: camelCase
        splitting happens later, in :meth:`reformulate`.  *report* is accepted
        for signature symmetry with :meth:`candidates` (a candidate's weight
        does not depend on it).
        """
        cb_only = getattr(self.cfg, "ablate_query", "full") == "cb_only"
        weights: dict[str, float] = {}
        for term, kind in candidate_terms:
            base = KIND_WEIGHTS.get(kind, 1.0) if not cb_only else 1.0
            weights[term] = base * (1.0 + scores.get(term, 0.0))
        return weights

    def reformulate(self, report: dict) -> dict:
        """Return ``{"terms": [(term, weight)], "vector": np.ndarray}``.

        ``cfg.ablate_query`` selects the candidate/weighting path: ``"full"``
        (rules + CodeBERT), ``"rule_only"`` (rules, no CodeBERT), ``"cb_only"``
        (report tokens, flat CodeBERT weight) or ``"nqr"`` (no reformulation:
        the report's own tokens, unweighted).
        """
        text = self._text(report)
        mode = getattr(self.cfg, "ablate_query", "full")

        # Axis E: no reformulation at all -- before any candidate or CodeBERT
        # work, so no scorer is ever consulted.
        if mode == "nqr":
            return {"terms": [], "vector": self._raw_query_vector(text)}

        seg = segment_report(text)

        weights: dict[str, float] = {}

        def bump(term: str, weight: float) -> None:
            if not term:
                return
            if weight > weights.get(term, 0.0):
                weights[term] = weight

        if mode == "cb_only":
            candidate_terms = self.candidates(report, mode="tokens")
        else:
            candidate_terms = self.candidates(report)

        # CodeBERT re-weights candidates against the report context.  The
        # "rule_only" ablation skips this block entirely, so `scores` stays
        # empty and every candidate keeps its bare kind weight.
        scores: dict[str, float] = {}
        if (
            mode != "rule_only"
            and self.codebert_scorer is not None
            and candidate_terms
        ):
            try:
                raw = self.codebert_scorer.score(
                    text, [term for term, _ in candidate_terms]
                )
            except Exception as exc:  # noqa: BLE001 - never fail reformulation
                logger.warning("CodeBERT scoring failed in reformulate: %s", exc)
                raw = []
            for (term, _kind), score in zip(candidate_terms, raw):
                scores[term] = float(score)

        # step 4: expand every candidate identifier.  The parts are lower-cased
        # before they are weighted: the query Word2Vec vocabulary is entirely
        # lower-case (``CLabel`` -> ``clabel``), so a surface-cased part is OOV
        # and step 5 would silently drop it from the weighted mean.  Measured on
        # AspectJ, 39.6 of ``full``'s 123 raw terms per report (32%) -- ``Bug``
        # in every report, ``Exception``, ``String``, ``Class``, ``Method``,
        # ``Object``, ``Aspect`` -- were lost to case alone before this.
        term_weights = self.term_weights(report, candidate_terms, scores)
        for term, base in term_weights.items():
            for part in split_identifier(term):
                bump(part.lower(), base)

        # step 1/3: natural-language terms (lowercase, stopword-filter, lemma)
        stop = _stopwords()
        for segment in seg["nl"]:
            for token in _TOKEN_RE.findall(segment.lower()):
                token = token.strip("._")
                if not token or token in stop or token.isdigit():
                    continue
                bump(_lemma(token), NL_WEIGHT)

        # code-structure tokens keep ``.`` ``_`` ``()`` ``:``; they are still
        # lower-cased and stopword-filtered like the NL words.  A code *segment*
        # is set by :data:`_CODE_MARKERS` (structure markers, an extension, a
        # dotted name), not by a stopword list, so a line like
        # ``at ConsoleView.java:45 in the org.eclipse.ui package`` arrives whole:
        # without this, ``at``/``in``/``the`` were weighted as code tokens (22.3
        # stopwords per report on AspectJ, ``at`` 4384 times).
        for segment in seg["code"]:
            for token in _TOKEN_RE.findall(segment.lower()):
                token = token.strip("():;,")
                if not token or token.isdigit() or token in stop:
                    continue
                bump(token, NL_WEIGHT)

        terms = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))

        # step 5: weighted mean of the Word2Vec vectors of known terms
        vecs, ws = [], []
        for term, weight in terms:
            if self._known(term):
                vec = self._vector(term)
                if vec is not None:
                    vecs.append(vec)
                    ws.append(weight)
        if vecs:
            vector = np.average(np.vstack(vecs), axis=0, weights=ws)
        else:
            vector = self._fallback_vector(text)

        vector = np.asarray(vector, dtype=float)
        return {"terms": terms, "vector": vector}

    def _raw_query_vector(self, text: str) -> np.ndarray:
        """Unweighted mean of the report's own tokens (axis E, no reformulation).

        Deliberately stricter than :meth:`_fallback_vector`: stopwords and pure
        digits are dropped, so the query is the mean of the report's meaningful
        known tokens only.  When no such token is known it delegates to
        :meth:`_fallback_vector`, whose single-token report still yields that
        token's vector (and only a fully out-of-vocabulary report yields zeros).
        """
        stop = _stopwords()
        vecs = []
        for token in _TOKEN_RE.findall(text.lower()):
            if token in stop or token.isdigit():
                continue
            if self._known(token):
                vec = self._vector(token)
                if vec is not None:
                    vecs.append(vec)
        if vecs:
            return np.mean(np.vstack(vecs), axis=0)
        return self._fallback_vector(text)

    def _fallback_vector(self, text: str) -> np.ndarray:
        """Mean vector over all tokens of the report (Review Focus #4)."""
        size = getattr(self.w2v, "vector_size", None) or getattr(
            self.cfg, "dim", 300
        )
        tokens = _TOKEN_RE.findall(text.lower())
        vecs = []
        for token in tokens:
            if self._known(token):
                vec = self._vector(token)
                if vec is not None:
                    vecs.append(vec)
        if vecs:
            return np.mean(np.vstack(vecs), axis=0)
        return np.zeros(size, dtype=float)
