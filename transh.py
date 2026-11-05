"""TransH knowledge-graph embeddings for the MBL_CKG localizer.

Trains a self-implemented `TransH <https://www.aaai.org/ocs/index.php/AAAI/AAAI14/paper/view/8531>`_
model over the code knowledge graph produced by :mod:`kg_builder`, and exposes one
vector per triple for downstream alignment and localisation.

Entity vectors are warm-started from a small :class:`gensim.models.Word2Vec`
trained on camelCase/underscore-split tokens of the entity names, so that
identifiers sharing lexical material start close together.

Triple vector definition (spec §4[2a], decision #4): for a triple ``(h, r, t)``
the vector is ``h⊥ + r``, where ``h⊥ = h − (w_r·h) w_r`` is the head projected
onto the relation hyperplane and ``w_r`` is the unit L2-normalised relation
normal.  The relation embedding stays in the vector so the "relations matter"
claim of RQ3 is representable.

Everything is seeded (R4): gensim runs with ``workers=1`` and a fixed seed, and
torch is seeded for both parameter initialisation and negative sampling.
"""

from __future__ import annotations

import re

import numpy as np
import torch
import torch.nn as nn
from gensim.models import Word2Vec

from config import Config

__all__ = [
    "build_entity_initialization",
    "TransH",
    "train_transh",
]

# Split an identifier into alphanumeric runs, then split each run on camelCase
# boundaries: "BrowserManager" -> ["browser", "manager"].
_ALNUM_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

_EPS = 1e-12


def _tokenize(name: str) -> list[str]:
    """Split an identifier into lower-cased tokens.

    ``org.aspectj.BrowserManager`` -> ``["org", "aspectj", "browser", "manager"]``.
    """
    tokens: list[str] = []
    for run in _ALNUM_RE.findall(name or ""):
        for piece in _CAMEL_RE.split(run):
            if piece:
                tokens.append(piece.lower())
    return tokens


def build_entity_initialization(names: list[str], dim: int, seed: int) -> np.ndarray:
    """Return warm-start vectors for *names*, shape ``(len(names), dim)``.

    A small Word2Vec is trained on the tokenised names; each name is the mean of
    its token vectors.  Names whose tokens are all out-of-vocabulary (or which
    yield no tokens at all) receive a seeded random unit vector.

    Deterministic under *seed*: gensim is run with ``workers=1`` (the default
    ``workers=4`` is nondeterministic) and ``seed=seed``.
    """
    sentences = [_tokenize(name) for name in names]

    model: Word2Vec | None = None
    if any(sentences):
        model = Word2Vec(
            sentences=sentences,
            vector_size=dim,
            window=5,
            min_count=1,
            workers=1,
            seed=seed,
            sg=0,
        )

    rng = np.random.RandomState(seed)
    out = np.zeros((len(names), dim), dtype="float32")
    for i, tokens in enumerate(sentences):
        vecs = []
        if model is not None:
            vecs = [model.wv[token] for token in tokens if token in model.wv]
        if vecs:
            out[i] = np.mean(np.asarray(vecs, dtype="float32"), axis=0)
        else:
            vec = rng.randn(dim).astype("float32")
            norm = float(np.linalg.norm(vec))
            out[i] = vec / norm if norm > 0.0 else vec
    return out


class TransH:
    """TransH model with an ``h⊥ + r`` triple representation.

    Parameters
    ----------
    dim:
        Embedding dimension.
    margin:
        Margin of the pairwise ranking loss.
    lr:
        Adam learning rate.
    seed:
        Seed for parameter initialisation and negative sampling.
    device:
        Torch device string; defaults to ``"cpu"`` (the installed torch is a
        CPU build).
    """

    def __init__(
        self,
        dim: int,
        margin: float = 1.0,
        lr: float = 1e-3,
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        self.dim = int(dim)
        self.margin = float(margin)
        self.lr = float(lr)
        self.seed = int(seed)
        self.device = torch.device(device)

        self.entity_emb: nn.Embedding | None = None
        self.relation_emb: nn.Embedding | None = None
        self.relation_norm: nn.Embedding | None = None

    # -- geometry ----------------------------------------------------------
    def _wr(self, rel_idx: torch.Tensor) -> torch.Tensor:
        """Unit relation hyperplane normals for the given relation indices."""
        norm = self.relation_norm(rel_idx)
        return norm / norm.norm(dim=-1, keepdim=True).clamp_min(_EPS)

    @staticmethod
    def _project(vec: torch.Tensor, wr: torch.Tensor) -> torch.Tensor:
        """Project *vec* onto the plane orthogonal to *wr* (``v − (w·v) w``)."""
        return vec - (vec * wr).sum(dim=-1, keepdim=True) * wr

    def _score(
        self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor, wr: torch.Tensor
    ) -> torch.Tensor:
        """``‖h⊥ + r − t⊥‖`` for the given (already embedded) triple parts."""
        return (self._project(h, wr) + r - self._project(t, wr)).norm(dim=-1)

    # -- training ----------------------------------------------------------
    def _init_parameters(self, num_entities: int, num_relations: int,
                         entity_init: np.ndarray | None) -> None:
        torch.manual_seed(self.seed)
        gen = torch.Generator(device="cpu").manual_seed(self.seed)

        self.entity_emb = nn.Embedding(num_entities, self.dim, device=self.device)
        if entity_init is not None:
            init = torch.as_tensor(np.asarray(entity_init), dtype=torch.float32)
            with torch.no_grad():
                self.entity_emb.weight.copy_(init.to(self.device))

        self.relation_emb = nn.Embedding(num_relations, self.dim, device=self.device)
        self.relation_norm = nn.Embedding(num_relations, self.dim, device=self.device)
        with torch.no_grad():
            self.relation_emb.weight.copy_(
                torch.randn(num_relations, self.dim, generator=gen) * 0.1
            )
            self.relation_norm.weight.copy_(
                torch.randn(num_relations, self.dim, generator=gen) * 0.1
            )

    def train(
        self,
        triples: list[tuple[int, int, int]],
        num_entities: int,
        num_relations: int,
        entity_init: np.ndarray | None,
        epochs: int,
        neg: int,
    ) -> list[float]:
        """Train with margin ranking loss; return per-epoch mean loss.

        Negatives are produced by corrupting the head or the tail of each
        positive triple with a random entity, drawn from a seeded generator.
        """
        if neg < 1:
            raise ValueError(f"neg must be >= 1, got {neg}")
        if num_entities < 1:
            raise ValueError(f"num_entities must be >= 1, got {num_entities}")

        self._init_parameters(num_entities, num_relations, entity_init)

        gen = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        params = [
            self.entity_emb.weight,
            self.relation_emb.weight,
            self.relation_norm.weight,
        ]
        optimizer = torch.optim.Adam(params, lr=self.lr)

        data = torch.as_tensor(
            np.asarray(triples, dtype="int64"), dtype=torch.long
        ).reshape(-1, 3)
        if data.numel() == 0:
            return []

        batch_size = 8192
        losses: list[float] = []
        n_triples = data.shape[0]

        for _ in range(epochs):
            epoch_loss = 0.0
            for start in range(0, n_triples, batch_size):
                batch = data[start:start + batch_size].to(self.device)
                size = batch.shape[0]
                h_idx, r_idx, t_idx = batch[:, 0], batch[:, 1], batch[:, 2]

                wr = self._wr(r_idx)
                h = self.entity_emb(h_idx)
                r = self.relation_emb(r_idx)
                t = self.entity_emb(t_idx)
                pos_score = self._score(h, r, t, wr)

                loss = torch.zeros((), device=self.device)
                for _ in range(neg):
                    corrupt_head = torch.rand(size, generator=gen) < 0.5
                    rand_e = torch.randint(
                        0, num_entities, (size,), generator=gen
                    ).to(self.device)
                    h_neg_idx = torch.where(corrupt_head, rand_e, h_idx)
                    t_neg_idx = torch.where(corrupt_head, t_idx, rand_e)
                    neg_score = self._score(
                        self.entity_emb(h_neg_idx),
                        r,
                        self.entity_emb(t_neg_idx),
                        wr,
                    )
                    loss = loss + torch.relu(
                        pos_score + self.margin - neg_score
                    ).mean()
                loss = loss / max(neg, 1)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * size

            losses.append(epoch_loss / n_triples)

        return losses

    # -- inference ---------------------------------------------------------
    def triple_vectors(
        self,
        triples: list[tuple[int, int, int]],
        relation_info: bool = True,
    ) -> np.ndarray:
        """Return one vector per triple as float32 ``(n, dim)``.

        The default (``relation_info=True``) is unchanged: ``h⊥ + r``.  With
        ``relation_info=False`` the relation term is dropped, returning
        ``h⊥`` (the nRI ablation, spec §4 decision 7); shape and dtype are the
        same in both branches.
        """
        if self.entity_emb is None:
            raise RuntimeError("TransH model is not trained/loaded yet")
        data = torch.as_tensor(
            np.asarray(triples, dtype="int64"), dtype=torch.long
        ).reshape(-1, 3).to(self.device)

        with torch.no_grad():
            h = self.entity_emb(data[:, 0])
            r = self.relation_emb(data[:, 1])
            wr = self._wr(data[:, 1])
            out = self._project(h, wr)
            if relation_info:
                out = out + r
        out = out.detach().cpu().numpy().astype("float32")
        assert np.isfinite(out).all(), "non-finite triple vectors"
        return out

    def entity_vectors(self, entity_ids) -> np.ndarray:
        """Raw entity embeddings, float32 ``(len(entity_ids), dim)``.

        The vector of an entity *as itself*: no relation hyperplane projection
        and no relation composition.  Used by the entity-only nRI control (axis
        F, ``rel_info="entities"``), where the localizer scores a method from
        its own entity vector alone.
        """
        if self.entity_emb is None:
            raise RuntimeError("TransH model is not trained/loaded yet")
        ids = torch.as_tensor(
            np.asarray(entity_ids, dtype="int64"), dtype=torch.long
        ).to(self.device)
        with torch.no_grad():
            out = self.entity_emb(ids)
        out = out.detach().cpu().numpy().astype("float32")
        assert np.isfinite(out).all(), "non-finite entity vectors"
        return out

    # -- persistence -------------------------------------------------------
    def save(self, path: str) -> None:
        """Save all parameters and hyper-parameters to an ``.npz`` file."""
        if self.entity_emb is None:
            raise RuntimeError("nothing to save: TransH model is not trained")
        np.savez(
            path,
            entity_emb=self.entity_emb.weight.detach().cpu().numpy(),
            relation_emb=self.relation_emb.weight.detach().cpu().numpy(),
            relation_norm=self.relation_norm.weight.detach().cpu().numpy(),
            dim=np.asarray(self.dim),
            margin=np.asarray(self.margin),
            lr=np.asarray(self.lr),
            seed=np.asarray(self.seed),
        )

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "TransH":
        """Load a model previously written by :meth:`save`."""
        with np.load(path) as data:
            model = cls(
                dim=int(data["dim"]),
                margin=float(data["margin"]),
                lr=float(data["lr"]),
                seed=int(data["seed"]),
                device=device,
            )
            entity_emb = data["entity_emb"]
            relation_emb = data["relation_emb"]
            relation_norm = data["relation_norm"]

        model.entity_emb = nn.Embedding(
            entity_emb.shape[0], model.dim, device=model.device
        )
        model.relation_emb = nn.Embedding(
            relation_emb.shape[0], model.dim, device=model.device
        )
        model.relation_norm = nn.Embedding(
            relation_norm.shape[0], model.dim, device=model.device
        )
        with torch.no_grad():
            model.entity_emb.weight.copy_(
                torch.as_tensor(entity_emb, dtype=torch.float32, device=model.device)
            )
            model.relation_emb.weight.copy_(
                torch.as_tensor(relation_emb, dtype=torch.float32, device=model.device)
            )
            model.relation_norm.weight.copy_(
                torch.as_tensor(relation_norm, dtype=torch.float32, device=model.device)
            )
        return model


def train_transh(kg: dict, cfg: Config) -> tuple[TransH, np.ndarray]:
    """Train TransH on the knowledge graph *kg* and return ``(model, vectors)``.

    Entity vectors are warm-started from the node names; relation names are
    mapped to contiguous integer ids in sorted order.  The caller is
    responsible for saving the model/vectors (e.g. to
    ``cache/transh_aspectj.npz``).
    """
    nodes = kg["nodes"]
    raw_triples = kg["triples"]

    names = [node["name"] for node in nodes]
    num_entities = len(nodes)

    relation_names = sorted({str(t[1]) for t in raw_triples})
    rel_to_id = {name: i for i, name in enumerate(relation_names)}
    triples = [
        (int(t[0]), rel_to_id[str(t[1])], int(t[2])) for t in raw_triples
    ]
    num_relations = len(relation_names)

    entity_init = build_entity_initialization(names, cfg.dim, cfg.seed)

    model = TransH(
        dim=cfg.dim,
        margin=cfg.transh_margin,
        lr=cfg.transh_lr,
        seed=cfg.seed,
        device="cpu",
    )
    model.train(
        triples,
        num_entities=num_entities,
        num_relations=num_relations,
        entity_init=entity_init,
        epochs=cfg.transh_epochs,
        neg=cfg.transh_neg,
    )
    vectors = model.triple_vectors(triples)
    assert np.isfinite(model.entity_emb.weight.detach().cpu().numpy()).all(), (
        "non-finite entity embeddings"
    )
    assert np.isfinite(model.relation_emb.weight.detach().cpu().numpy()).all(), (
        "non-finite relation embeddings"
    )
    assert np.isfinite(model.relation_norm.weight.detach().cpu().numpy()).all(), (
        "non-finite relation normals"
    )
    assert np.isfinite(vectors).all(), "non-finite triple vectors"
    return model, vectors
