"""经验教训：任务上下文、结构化抽取、双轨写入。"""

from ams.lessons.context import OUTCOMES, Outcome, TaskContext, ToolCall
from ams.lessons.extract import (
    LESSON_KINDS,
    REUSE_SCOPES,
    SEVERITIES,
    LessonDraft,
    extract_lesson,
    parse_lesson,
)
from ams.lessons.writer import (
    LessonWriteResult,
    LessonWriter,
    decide_scope,
    project_identities,
    render_rule_file,
    slugify,
)

__all__ = [
    "LESSON_KINDS",
    "OUTCOMES",
    "REUSE_SCOPES",
    "SEVERITIES",
    "LessonDraft",
    "LessonWriteResult",
    "LessonWriter",
    "Outcome",
    "TaskContext",
    "ToolCall",
    "decide_scope",
    "extract_lesson",
    "parse_lesson",
    "project_identities",
    "render_rule_file",
    "slugify",
]
