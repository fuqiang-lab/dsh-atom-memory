"""从真实记忆库抽取评测样本（只读）。

源库：``C:\\Users\\fuqia\\.dsh\\memory\\memory.db``（sqlite-vec 存储，256 维嵌入）。
产出：``tests/fixtures/real_memory_sample.json``

- **episodes**：L2 情景摘要 + 256 维向量 → 相当于本系统的 `atomic_fact` 记忆
- **entities**：L3 实体名 + 256 维向量 → 用于实体链接的精确率/召回率评测
- **links**：L2 的同会话/相邻链接 → 相关性评测的 ground truth

向量以 float32 小端 + base64 存放：既保持原值，又不让 JSON 膨胀成文本浮点数组。

用法：

    python bench/extract_real_fixture.py --projects 8 --episodes-per-project 12 --entities 80
"""

from __future__ import annotations

import argparse
import base64
import json
import sqlite3
import struct
from pathlib import Path

SOURCE = Path(r"C:\Users\fuqia\.dsh\memory\memory.db")
OUTPUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "real_memory_sample.json"

DIM = 256
CHUNK_ROW_BYTES = DIM * 4


def open_source(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise SystemExit(f"源库不存在：{path}")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def load_vectors(connection: sqlite3.Connection, table: str) -> dict[int, list[float]]:
    """把 vec0 的分块 vectors 还原成 ``{ord: [256 floats]}``。"""
    vectors: dict[int, list[float]] = {}
    rows = connection.execute(
        # 分块表的 chunk 序号就是它自己的 rowid（vec0 内部约定）
        f"SELECT rowid AS chunk_id, vectors FROM {table}_vector_chunks00 ORDER BY rowid"
    ).fetchall()
    for row in rows:
        blob = row["vectors"]
        per_chunk = len(blob) // CHUNK_ROW_BYTES
        base = (int(row["chunk_id"]) - 1) * per_chunk
        for offset in range(per_chunk):
            start = offset * CHUNK_ROW_BYTES
            chunk = blob[start : start + CHUNK_ROW_BYTES]
            if len(chunk) != CHUNK_ROW_BYTES or not any(chunk):
                continue
            values = struct.unpack(f"<{DIM}f", chunk)
            if not any(values):
                continue  # 未使用槽位
            vectors[base + offset + 1] = list(values)
    return vectors


def encode(vector: list[float]) -> str:
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def pick_projects(connection: sqlite3.Connection, limit: int) -> list[str]:
    rows = connection.execute(
        "SELECT project_id, count(*) AS total FROM l2_episodes GROUP BY project_id "
        "HAVING total >= 8 ORDER BY total DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [row["project_id"] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--projects", type=int, default=15)
    parser.add_argument("--episodes-per-project", type=int, default=20)
    parser.add_argument("--entities", type=int, default=200)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    connection = open_source(SOURCE)
    episode_vectors = load_vectors(connection, "vec_l2")
    entity_vectors = load_vectors(connection, "vec_l3_entity")

    projects = pick_projects(connection, args.projects)
    episodes: list[dict] = []
    for project_id in projects:
        rows = connection.execute(
            "SELECT ord, memory_id, project_id, session_key, summary, event_type, outcome, "
            "importance, created_at FROM l2_episodes WHERE project_id = ? "
            "ORDER BY importance DESC, created_at DESC LIMIT ?",
            (project_id, args.episodes_per_project),
        ).fetchall()
        for row in rows:
            vector = episode_vectors.get(int(row["ord"]))
            if vector is None:
                continue
            episodes.append(
                {
                    "ord": int(row["ord"]),
                    "memory_id": row["memory_id"],
                    "project_id": row["project_id"],
                    "session_key": row["session_key"],
                    "summary": row["summary"],
                    "event_type": row["event_type"],
                    "outcome": row["outcome"],
                    "importance": row["importance"],
                    "created_at": row["created_at"],
                    "vector": encode(vector),
                }
            )

    # 实体只在被抽中的项目里取：否则大量实体永远不会出现在样本摘要中，
    # 链接召回率的 ground truth 会被人为清空。
    entities: list[dict] = []
    placeholders = ", ".join("?" for _ in projects)
    rows = connection.execute(
        f"SELECT ord, entity_id, project_id, name, aliases FROM l3_entities "
        f"WHERE project_id IN ({placeholders}) ORDER BY project_id, ord",
        tuple(projects),
    ).fetchall()
    for row in rows:
        vector = entity_vectors.get(int(row["ord"]))
        if vector is None:
            continue
        name = (row["name"] or "").strip()
        if len(name) < 2:
            continue
        entities.append(
            {
                "ord": int(row["ord"]),
                "entity_id": row["entity_id"],
                "project_id": row["project_id"],
                "name": name,
                "aliases": json.loads(row["aliases"] or "[]"),
                "vector": encode(vector),
            }
        )
        if len(entities) >= args.entities:
            break

    sampled_ids = {episode["memory_id"] for episode in episodes}
    links: list[dict] = []
    for row in connection.execute("SELECT project_id, src_id, dst_id, kind FROM l2_links").fetchall():
        if row["src_id"] in sampled_ids and row["dst_id"] in sampled_ids:
            links.append(
                {"project_id": row["project_id"], "src": row["src_id"], "dst": row["dst_id"], "kind": row["kind"]}
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": str(SOURCE),
        "embedding_dim": DIM,
        "projects": projects,
        "episodes": episodes,
        "entities": entities,
        "links": links,
    }
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"episodes={len(episodes)} entities={len(entities)} links={len(links)} -> {args.out}")
    print(f"size={args.out.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
