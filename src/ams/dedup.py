"""Dedup key (design G6).

Main key: a semantic-slot key over (project, subject, predicate, object, day,
attributed_to). It is what "the same fact" means; a text hash is only a secondary
key for catching paraphrases that slipped past the slot extraction.

Two rules that follow from the key definition, both intentional:

* Same slot, different object is *not* a duplicate — it is a candidate
  contradiction. "ships Wednesday" and "ships Thursday" are two facts that
  conflict, not one fact recorded twice.
* ``attributed_to`` is part of the key. A user assertion and an agent inference
  must stay separate rows, forever, or an inference can silently overwrite the
  user's own words.

Time granularity is the *day*: session timestamps differ by seconds, so a
second-resolution key would never dedup anything.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass

from ams.models.fact import AttributedTo

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[，。、；：！？,.;:!?\"'“”‘’()（）\[\]【】]+")

# Slot labels that mean "the extractor had nothing to say here". Kept empty in the
# key so that a missing subject does not fabricate a different identity.
_EMPTY_SLOTS = frozenset({"", "na", "n/a", "none", "null", "-"})


def normalize_slot(value: str | None) -> str:
    """Normalise a slot for identity purposes only.

    Lowercase, NFKC, strip punctuation and collapse whitespace. No stemming and no
    cross-language normalisation: both change identity in ways the extractor cannot
    undo, and a wrong merge is worse than a missed merge.
    """
    if not value:
        return ""
    text = unicodedata.normalize("NFKC", value).strip().lower()
    text = _PUNCT.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    return "" if text in _EMPTY_SLOTS else text


def normalize_text_hash(statement: str) -> str:
    """Secondary key: order-sensitive but case/whitespace-insensitive hash."""
    return hashlib.sha256(normalize_slot(statement).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SlotKey:
    """The semantic slot identity of a fact."""

    project_id: str
    subject: str
    predicate: str
    object: str
    valid_from_day: str
    attributed_to: AttributedTo

    @classmethod
    def build(
        cls,
        *,
        project_id: str,
        subject_norm: str,
        predicate_norm: str,
        object_norm: str,
        valid_from: str | None,
        attributed_to: AttributedTo,
    ) -> SlotKey:
        return cls(
            project_id=project_id.strip(),
            subject=normalize_slot(subject_norm),
            predicate=normalize_slot(predicate_norm),
            object=normalize_slot(object_norm),
            valid_from_day=(valid_from or "")[:10],
            attributed_to=attributed_to,
        )

    @property
    def is_slotless(self) -> bool:
        """True when the extractor produced no usable slots.

        A slotless fact cannot be deduped by slot, so callers fall back to the text
        hash. This is a quality signal, not an error — it is counted in the eval
        report as ``slot_coverage``.
        """
        return not (self.subject or self.predicate or self.object)

    def fingerprint(self) -> str:
        raw = "\x1f".join(
            [
                self.project_id,
                self.subject,
                self.predicate,
                self.object,
                self.valid_from_day,
                str(self.attributed_to),
            ]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def same_slot_as(self, other: SlotKey) -> bool:
        """Same (project, subject, predicate, day, who) with any object.

        Used to detect potential contradictions: differing objects on one slot.
        """
        return (
            self.project_id == other.project_id
            and self.subject == other.subject
            and self.predicate == other.predicate
            and self.valid_from_day == other.valid_from_day
            and self.attributed_to == other.attributed_to
        )