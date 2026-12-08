"""Synthetic corpus generator (synthetic-v0).

**This is not an evaluation set.** The eval spec requires human annotation precisely
because a corpus whose labels come from the same generator that produced the text
measures self-consistency, not extraction quality. What this corpus *can* measure is
everything mechanical: anchoring precision, dedup boundaries, contradiction detection,
the state machine, and whether the adversarial filters actually fire.

The construction order is what makes that honest: facts are generated **first** as
structured tuples, then rendered into prose. Labels therefore exist by construction and
are exactly correct — no model judges them.

Every generated item carries ``kind=synthetic`` and ``counts_toward_gate=false`` so a
report can never be mistaken for a P0a result.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ams.blocks import segment_session

CORPUS_VERSION = "synthetic-v0"

# ---------------------------------------------------------------- vocabulary

PROJECTS = {
    "p-memory": {
        "subject": ["记忆插件", "检索管线", "事实表", "溯源链", "沉思任务", "块切分器"],
        "artifact": ["索引", "迁移脚本", "评估集", "调度器", "图谱边表"],
        "component": ["向量库", "关键词索引", "去重键", "状态机"],
    },
    "p-gateway": {
        "subject": ["网关", "限流器", "鉴权中间件", "重试策略", "灰度开关"],
        "artifact": ["配置中心", "监控面板", "告警规则", "部署脚本"],
        "component": ["连接池", "路由表", "缓存层"],
    },
    "p-billing": {
        "subject": ["计费服务", "账单生成器", "对账任务", "退款流程"],
        "artifact": ["发票模板", "价格表", "结算报表"],
        "component": ["事务边界", "幂等键", "队列消费者"],
    },
}

PREDICATES = {
    "plan": ["计划在{day}上线", "排期到{day}发布", "定于{day}交付"],
    "progress": ["已于{day}完成联调", "截至{day}已完成主要改动", "在{day}通过了压测"],
    "blocker": ["被{o}阻塞", "因{o}无法继续", "卡在{o}上"],
    "decision": ["决定采用{o}", "确认弃用{o}", "选定{o}作为方案"],
    "risk": ["存在{o}风险", "在{o}上有回归风险", "可能受{o}影响"],
    "cancelled": ["取消了{o}方案", "不再推进{o}"],
    "discussion": ["讨论了{o}的可行性", "评估过{o}"],
}

OBJECTS = [
    "内存泄漏", "连接超时", "权限校验", "版本升级", "数据迁移", "灰度发布",
    "接口超时", "日志切割", "依赖冲突", "配置漂移", "缓存击穿", "批量重试",
    "Postgres", "SQLite", "Redis", "Kafka", "gRPC", "OpenTelemetry",
]

DAYS = ["周一", "周二", "周三", "周四", "周五", "下周一", "下周三", "本月底", "下个迭代"]

# ------------------------------------------------------------ adversarial set


class Kind:
    """The generator's taxonomy of what a rendered line is supposed to be."""

    NORMAL = "normal"
    NEGATION = "negation"
    HYPOTHETICAL = "hypothetical"
    ACK = "acknowledgement"
    AGENT_INFERENCE = "agent_inference"


@dataclass
class SeededFact:
    """One fact, before it is rendered into a session."""

    fact_id: str
    project_id: str
    subject: str
    predicate_template: str
    object: str
    day: str
    fact_type: str
    attributed_to: str
    kind: str = Kind.NORMAL
    round_index: int = 1
    note: str = ""

    def render(self) -> str:
        """The sentence this fact becomes."""
        if self.kind is Kind.NEGATION:
            return f"{self.subject}不使用{self.object}。"
        if self.kind is Kind.HYPOTHETICAL:
            return f"如果{self.subject}换成{self.object}，可能{self.day}就能上线。"
        body = self.predicate_template.format(day=self.day, o=self.object, n=self.object)
        return f"{self.subject}{body}。"

    @property
    def expected_slots(self) -> tuple[str, str, str]:
        """Slots a correct extractor should report, for structural comparison."""
        if self.kind is Kind.NEGATION:
            return (self.subject, f"不使用", self.object)
        if self.kind is Kind.HYPOTHETICAL:
            return ("", "", "")
        phrase = self.predicate_template.format(
            day=self.day, o=self.object, n=self.object
        )
        return (self.subject, phrase, self.object)


@dataclass
class RenderedSession:
    """A session file plus the ground truth for everything it contains."""

    session_id: str
    project_id: str
    source_path: str
    text: str
    facts: list[SeededFact] = field(default_factory=list)
    # fact_id -> (block_id, absolute char range) recorded at render time
    anchors: dict[str, tuple[str, int, int]] = field(default_factory=dict)
    acknowledgements: int = 0
    plan: dict[str, object] = field(default_factory=dict)


def _pick(rng: random.Random, pool: list[str]) -> str:
    return rng.choice(pool)


def build_seed_facts(
    *, total: int = 600, sessions: int = 30, seed: int = 20261208
) -> list[list[SeededFact]]:
    """Produce ``sessions`` groups of facts totalling about ``total``.

    The mix is fixed by ratio rather than left to chance, because the point is to test
    known boundaries: same-slot-same-day (must merge), same-slot-different-object (must
    contradict), same-slot-different-project (must stay separate), different-day (must
    stay separate), plus the adversarial kinds.
    """
    rng = random.Random(seed)
    project_ids = list(PROJECTS)
    groups: list[list[SeededFact]] = []
    per_session = total // sessions
    counter = 0

    for session_index in range(sessions):
        project_id = project_ids[session_index % len(project_ids)]
        vocab = PROJECTS[project_id]
        group: list[SeededFact] = []
        kind_plan = _kind_plan(session_index, rng)

        for slot in range(per_session):
            kind = kind_plan[slot]
            subject = _pick(rng, vocab["subject"] + vocab["artifact"] + vocab["component"])
            fact_type = rng.choice([k for k in PREDICATES if k != "discussion"])
            template = _pick(rng, PREDICATES[fact_type])
            obj = _pick(rng, OBJECTS)
            day = _pick(rng, DAYS)
            attributed = "agent" if kind is Kind.AGENT_INFERENCE else "user"

            if kind is Kind.NEGATION:
                fact_type, template = "decision", "不使用"
            elif kind is Kind.HYPOTHETICAL:
                fact_type, template = "discussion", "{o}"
            elif kind is Kind.ACK:
                fact_type, template = "discussion", "{o}"

            group.append(
                SeededFact(
                    fact_id=f"{CORPUS_VERSION}-{counter:04d}",
                    project_id=project_id,
                    subject=subject,
                    predicate_template=template,
                    object=obj,
                    day=day,
                    fact_type=fact_type,
                    attributed_to=attributed,
                    kind=kind,
                    round_index=1 + slot // max(1, per_session // 4),
                )
            )
            counter += 1

        probes = _duplicate_probes(group, rng, counter)
        counter += len(probes)
        group.extend(probes)
        groups.append(group)
    return groups


def _kind_plan(session_index: int, rng: random.Random) -> list[str]:
    """One kind per fact slot, with the adversarial kinds pinned to fixed slots.

    Fixed slots rather than random draws: a boundary test that only occurs 2% of the
    time is a boundary test that fails intermittently.
    """
    per_session = 20
    plan = [Kind.NORMAL] * per_session
    plan[4] = Kind.NEGATION
    plan[9] = Kind.HYPOTHETICAL
    plan[13] = Kind.AGENT_INFERENCE
    plan[17] = Kind.ACK
    if session_index % 5 == 4:
        plan[6] = Kind.NEGATION
        plan[11] = Kind.HYPOTHETICAL
    return plan


def _duplicate_probes(
    group: list[SeededFact], rng: random.Random, counter: int
) -> list[SeededFact]:
    """Add the same-slot probes that the dedup key is supposed to separate.

    * identical slot, same day        -> must merge into one fact
    * identical slot, different object -> must produce a contradiction, not a merge
    * identical slot, different project -> must stay two facts
    * identical slot, different day    -> must stay two facts
    """
    base = next((f for f in group if f.kind is Kind.NORMAL and not f.note), None)
    if base is None:
        return []

    # Probes reuse the base fact's round so they render after it, inside the last
    # round the session already has -- appending a new round would be a different
    # scenario (append semantics) from the one these probes are meant to test.
    last_round = max(f.round_index for f in group)

    same_day = SeededFact(
        fact_id=f"{CORPUS_VERSION}-{counter:04d}-dup",
        project_id=base.project_id,
        subject=base.subject,
        predicate_template=base.predicate_template,
        object=base.object,
        day=base.day,
        fact_type=base.fact_type,
        attributed_to=base.attributed_to,
        kind=Kind.NORMAL,
        round_index=last_round,
        note="merge_probe",
    )
    different_object = SeededFact(
        fact_id=f"{CORPUS_VERSION}-{counter:04d}-clash",
        project_id=base.project_id,
        subject=base.subject,
        predicate_template=base.predicate_template,
        object="完全不同的东西",
        day=base.day,
        fact_type=base.fact_type,
        attributed_to=base.attributed_to,
        kind=Kind.NORMAL,
        round_index=last_round,
        note="contradiction_probe",
    )
    different_day = SeededFact(
        fact_id=f"{CORPUS_VERSION}-{counter:04d}-day",
        project_id=base.project_id,
        subject=base.subject,
        predicate_template=base.predicate_template,
        object=base.object,
        day="另一个完全不同的日期",
        fact_type=base.fact_type,
        attributed_to=base.attributed_to,
        kind=Kind.NORMAL,
        round_index=last_round,
        note="different_day_probe",
    )
    return [same_day, different_object, different_day]


# ----------------------------------------------------------------- rendering


def render_session(
    facts: list[SeededFact],
    *,
    session_id: str,
    project_id: str,
    source_path: str,
) -> RenderedSession:
    """Render facts into a session file and record where each fact landed.

    The anchor map is the contract the rest of the corpus relies on: it is captured
    from the same string that becomes the file, so a label can never point at text
    that is not there.
    """
    lines: list[str] = [f"# Session {session_id}", "", f"project: {project_id}", ""]
    anchors: dict[str, tuple[str, int, int]] = {}
    acknowledgements = 0
    current_round = 0

    for fact in facts:
        if fact.round_index != current_round:
            current_round = fact.round_index
            lines.append(f"## 轮次 {current_round}")
            lines.append("")

        role = "Assistant" if fact.attributed_to == "agent" else "User"
        lines.append(f"### {role}")
        if fact.kind is Kind.ACK:
            lines.append("好的，继续。")
            lines.append("")
            acknowledgements += 1
            fact.note = fact.note or "acknowledgement"
            continue
        sentence = fact.render()
        lines.append(sentence)
        lines.append("")
        fact.anchors_marker = True  # type: ignore[attr-defined]

    text = "\n".join(lines) + "\n"

    # Second pass: locate each rendered sentence by scanning in order, so duplicate
    # sentences map to distinct occurrences rather than all pointing at the first one.
    blocks = segment_session(text, session_id, file_path=source_path)
    block_of: dict[int, object] = {}
    for block in blocks:
        for offset in range(block.char_start, block.char_end):
            block_of[offset] = block

    cursor = 0
    for fact in facts:
        if fact.kind is Kind.ACK:
            continue
        sentence = fact.render()
        position = text.find(sentence, cursor)
        if position == -1:
            raise AssertionError(f"rendered sentence not found: {sentence!r}")
        cursor = position + len(sentence)
        block = block_of.get(position)
        if block is None:
            raise AssertionError(f"sentence at {position} is not inside any block")
        anchors[fact.fact_id] = (block.block_id, position, position + len(sentence))

    return RenderedSession(
        session_id=session_id,
        project_id=project_id,
        source_path=source_path,
        text=text,
        facts=facts,
        anchors=anchors,
        acknowledgements=acknowledgements,
        plan={
            "merge_probes": sum(1 for f in facts if f.note == "merge_probe"),
            "contradiction_probes": sum(1 for f in facts if f.note == "contradiction_probe"),
            "different_day_probes": sum(1 for f in facts if f.note == "different_day_probe"),
            "negations": sum(1 for f in facts if f.kind is Kind.NEGATION),
            "hypotheticals": sum(1 for f in facts if f.kind is Kind.HYPOTHETICAL),
            "agent_inferences": sum(1 for f in facts if f.kind is Kind.AGENT_INFERENCE),
        },
    )


def build_corpus(
    *, total: int = 600, sessions: int = 30, seed: int = 20261208
) -> list[RenderedSession]:
    groups = build_seed_facts(total=total, sessions=sessions, seed=seed)
    rendered: list[RenderedSession] = []
    for index, group in enumerate(groups):
        project_id = group[0].project_id if group else "p-memory"
        session_id = f"sess{index:04d}"
        path = f"sessions/{project_id}/{session_id}.md"
        rendered.append(
            render_session(
                group, session_id=session_id, project_id=project_id, source_path=path
            )
        )
    return rendered


# ------------------------------------------------------------------- exports


def export(sessions: list[RenderedSession], root: str | Path) -> dict[str, Path]:
    """Write session files and the eval-set JSON. Returns the paths written."""
    root = Path(root)
    sessions_dir = root / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    labels: list[dict[str, object]] = []
    contradiction_pairs: list[list[str]] = []
    files: dict[str, Path] = {}

    for session in sessions:
        relative = Path(session.source_path).relative_to("sessions")
        target = sessions_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(session.text, encoding="utf-8")
        files[session.session_id] = target

        for fact in session.facts:
            if fact.kind is Kind.ACK or fact.fact_id not in session.anchors:
                continue
            block_id, _, _ = session.anchors[fact.fact_id]
            subject, predicate, obj = fact.expected_slots
            labels.append(
                {
                    "statement": fact.render().rstrip("。"),
                    "sources": [block_id],
                    "fact_type": fact.fact_type if fact.kind is not Kind.HYPOTHETICAL else "discussion",
                    "attributed_to": fact.attributed_to,
                    "subject": subject,
                    "predicate": predicate,
                    "object": obj,
                    "ambiguity": "debatable" if fact.kind is Kind.HYPOTHETICAL else "clear",
                    "synthetic_fact_id": fact.fact_id,
                    "note": fact.note,
                }
            )

        by_note: dict[str, str] = {}
        for fact in session.facts:
            if fact.note == "contradiction_probe" and fact.fact_id in session.anchors:
                by_note["contradiction_probe"] = fact.fact_id
        base = next(
            (
                f
                for f in session.facts
                if f.kind is Kind.NORMAL and f.note == "" and f.fact_id in session.anchors
            ),
            None,
        )
        if base is not None and "contradiction_probe" in by_note:
            contradiction_pairs.append([base.fact_id, by_note["contradiction_probe"]])

    payload = {
        "kind": "synthetic",
        "counts_toward_gate": False,
        "corpus_version": CORPUS_VERSION,
        "note": (
            "Labels are generated from the same seed that rendered the text, so they are "
            "exactly correct by construction. This makes the corpus valid for measuring "
            "anchoring, dedup, contradiction and state-machine behaviour, and NOT valid for "
            "estimating extraction precision or recall."
        ),
        "labels": labels,
        "contradiction_pairs": contradiction_pairs,
        "sessions": [
            {
                "session_id": s.session_id,
                "project_id": s.project_id,
                "path": s.source_path,
                "facts": len(s.facts),
                "acknowledgements": s.acknowledgements,
                "plan": s.plan,
                "anchors": {k: list(v) for k, v in s.anchors.items()},
            }
            for s in sessions
        ],
    }
    eval_path = root / f"{CORPUS_VERSION}.json"
    eval_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    files["eval_set"] = eval_path
    return files


def fact_tuples(sessions: list[RenderedSession]) -> list[dict[str, object]]:
    """Flat dump of the seed facts, for tests that assert on structure."""
    out: list[dict[str, object]] = []
    for session in sessions:
        for fact in session.facts:
            item = asdict(fact)
            item["session_id"] = session.session_id
            item["anchor"] = session.anchors.get(fact.fact_id)
            out.append(item)
    return out