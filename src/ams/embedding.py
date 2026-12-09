"""Local embedding model, loaded from a vendored snapshot.

The model is a *file*, not a service. That is the whole point of this module: the
system must retrieve without a network, without an API key and without the side
LLM, so the encoder is a directory of weights in ``models/`` and nothing else.

What is vendored is ``BAAI/bge-small-zh-v1.5`` — 512 dimensions, 512 token window,
Chinese-first. The English variant was rejected on evidence rather than taste: its
vocabulary is the 30k-word English WordPiece table, so every Chinese query
tokenised to ``[UNK]`` and every Chinese fact encoded to the same all-``[UNK]``
vector. A path that returns a constant similarity for the whole corpus is worse
than an absent path, because fusion still credits it.

Three details the contract depends on:

* **CLS pooling, not mean pooling.** BGE is trained with the ``[CLS]`` token as the
  sentence representation. Mean pooling over a v1.5 BGE checkpoint is a different
  space than the one the model was fitted in, and cosine values computed there are
  not comparable to any threshold tuned later.
* **L2 normalisation here, not in the index.** ``index._similarity`` converts L2
  distance to cosine using ``1 - d²/2``, which is only the cosine when both vectors
  are unit length. Normalising at this boundary keeps that identity true.
* **The query prefix.** BGE-zh wants ``"为这个句子生成表示以用于检索相关文章："``
  on queries and *not* on passages. It reads like folklore but it is the
  instruction the checkpoint was trained under; dropping it costs recall silently,
  which is the kind of loss that looks like "the vector path does not help" later.

Loading is lazy and cached per process. Importing this module must stay cheap —
``torch`` and ``transformers`` are heavy, and most runs (tests, CLI inspection,
degraded deployments) never embed anything.
"""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

# ``models/<repo-dir>/snapshots/<revision>``, mirroring the HuggingFace cache
# layout so a directory fetched by ``huggingface_hub`` can be used unmodified.
DEFAULT_MODEL_REPO = "models--BAAI--bge-small-zh-v1.5"
MODEL_ROOT_ENV = "AMS_MODEL_ROOT"
MODEL_REPO_ENV = "AMS_MODEL_REPO"
DIMENSIONS = 512
MAX_TOKENS = 512

# See the module docstring. Chinese BGE scores queries worse without it.
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："


class EmbeddingUnavailable(RuntimeError):
    """The vendored model is missing or its runtime is absent."""


def model_root() -> Path:
    """Directory holding the model snapshots.

    ``AMS_MODEL_ROOT`` wins so a deployment can point at a read-only mount; the
    default is the repository's ``models/`` resolved from this file, which is what
    makes a checkout self-contained.
    """
    override = os.environ.get(MODEL_ROOT_ENV)
    if override:
        return Path(override)
    # src/ams/embedding.py -> repository root
    return Path(__file__).resolve().parents[2] / "models"


def snapshot_path(root: Path | None = None, repo: str | None = None) -> Path:
    """Resolve the single snapshot directory inside a repo directory.

    A snapshot hash is not something to hard-code: it changes on every re-download
    and a pinned hash turns a routine refresh into a code change. Exactly one
    snapshot is expected; zero or several is a configuration error worth raising,
    because silently picking one of two would mean indexing into a different space
    than the one the stored vectors came from.
    """
    base = (root or model_root()) / (repo or os.environ.get(MODEL_REPO_ENV, DEFAULT_MODEL_REPO))
    snapshots = base / "snapshots"
    if not snapshots.is_dir():
        raise EmbeddingUnavailable(
            f"no model snapshot at {snapshots}; set {MODEL_ROOT_ENV} or place the "
            f"snapshot under {base}"
        )
    found = sorted(p for p in snapshots.iterdir() if p.is_dir())
    if not found:
        raise EmbeddingUnavailable(f"empty snapshot directory: {snapshots}")
    if len(found) > 1:
        raise EmbeddingUnavailable(
            f"multiple snapshots under {snapshots}: {[p.name for p in found]}; "
            "keep exactly one so the index cannot be built in two vector spaces"
        )
    return found[0]


class LocalEmbedder:
    """Callable ``Sequence[str] -> list[list[float]]`` matching ``index.Embedder``.

    Deliberately shaped as a plain callable taking a batch: ``Indexer.ensure_vector_table``
    probes the dimension with a one-element batch, and the retriever embeds a single
    query at a time. A class that also cached, batched or truncated further would be a
    second configuration surface for something whose only job is determinism.
    """

    dimensions = DIMENSIONS

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._tokenizer = None
        self._model = None

    def __repr__(self) -> str:
        state = "loaded" if self._model is not None else "lazy"
        return f"LocalEmbedder({self._path or model_root()}, {state})"

    def _load(self) -> None:
        if self._model is not None:
            return
        path = self._path or snapshot_path()
        try:
            import torch  # noqa: F401  (import cost is the reason this is lazy)
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise EmbeddingUnavailable(
                "embedding needs torch and transformers; install the 'embed' extra"
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(str(path))
        self._model = AutoModel.from_pretrained(str(path))
        self._model.eval()
        self._path = path
        logger.debug("loaded embedding model from %s", path)

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            self._load()
            return self._encode(list(texts))

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query, with the instruction prefix.

        Separate from ``__call__`` on purpose: the index writes passages through the
        ``Embedder`` protocol and never needs the prefix, while a query always does.
        Folding the prefix into ``__call__`` would put it on the stored facts too.
        """
        with self._lock:
            self._load()
            return self._encode([QUERY_INSTRUCTION + query])[0]

    def _encode(self, texts: list[str]) -> list[list[float]]:
        import torch

        with torch.no_grad():
            batch = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS,
                return_tensors="pt",
            )
            hidden = self._model(**batch).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(hidden, dim=-1)
        return vectors.tolist()


def load_embedder(path: Path | None = None) -> LocalEmbedder | None:
    """Return a ready embedder, or ``None`` when the model is not installed.

    ``None`` rather than an exception on the default path: the design says the
    system runs without a model and degrades to BM25 + entity, and a deployment that
    never vendored the weights should behave exactly like the one that never asked
    for vectors. A caller that *requires* embeddings calls ``LocalEmbedder``
    directly and gets the error.
    """
    resolved = path
    if resolved is None:
        try:
            resolved = snapshot_path()
        except EmbeddingUnavailable as exc:
            logger.info("embeddings disabled: %s", exc)
            return None
    elif not resolved.is_dir():
        logger.info("embeddings disabled: %s is not a directory", resolved)
        return None
    return LocalEmbedder(resolved)