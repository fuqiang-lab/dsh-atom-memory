"""Error types.

Every error is raised at the layer that can describe the violation, and carries
enough context to act on it. Business-rule violations get their own class so the
caller never has to match on message text.
"""

from __future__ import annotations


class AmsError(Exception):
    """Base class for all AMS errors."""


class ConfigError(AmsError):
    """Invalid or inconsistent configuration."""


class LlmIsolationError(ConfigError):
    """The side LLM endpoint is not isolated from the session LLM endpoint.

    Invariant: the session LLM takes no part in memory writes, maintenance or
    retrieval internals. Isolation is enforced at the client layer, not by
    convention, so a shared endpoint is a startup failure.
    """


class SchemaError(AmsError):
    """Stored data violates a schema or state-machine rule."""


class ProvenanceError(AmsError):
    """A fact lacks provenance, or a source ref does not resolve to a real block."""


class DuplicateFactError(AmsError):
    """A fact collides with an existing fact on the dedup key."""