"""AMS — Agent memory system.

Layered design (see docs/新系统设计方案.md):

L0 原文     append-only Markdown sessions, block anchors, correction blocks  (truth)
L1 事实     atomic facts, provenance refs, dual-track time, three-axis state
L2 关系     typed edges (contradicts / supersedes / same_entity / ...)
L3 索引     FTS5 + vec0 + entity inverted index + time
L4 视图     event clusters, lessons, playbooks, progress skeletons
L5 查询     recall -> fuse -> expand -> prune -> pack
L6 治理     audit, rebuild, forgetting, evaluation

Invariants: source is append-only; facts are evidenced assertions; every derived
layer is rebuildable; the project is the default retrieval fence; no fact without
provenance enters active memory; contradictions are surfaced, not resolved — and
every derived view must be reproducible by the live path.
"""

from ams.errors import (
    AmsError,
    ConfigError,
    DuplicateFactError,
    LlmIsolationError,
    ProvenanceError,
    SchemaError,
)
from ams.models.fact import (
    AttributedTo,
    Fact,
    FactSource,
    Lifecycle,
    Validity,
    Visibility,
)
from ams.models.scope import Scope

__all__ = [
    "AmsError",
    "AttributedTo",
    "ConfigError",
    "DuplicateFactError",
    "Fact",
    "FactSource",
    "Lifecycle",
    "LlmIsolationError",
    "ProvenanceError",
    "SchemaError",
    "Scope",
    "Validity",
    "Visibility",
]

__version__ = "0.1.0"