"""Skill 文件系统布局（说明书 §3 存储组件清单、§4.4）。

    ~/.agents/skills/{name}/SKILL.md                    全局正式目录
    ~/.agents/skills/.pending/{name}/SKILL.md           审批暂存区（唯一内部状态目录）
    ~/.agents/skills/.pending/{name}/request.json       审批元数据
    {project}/.agents/skills/{name}/SKILL.md            项目级正式目录

写入一律"临时文件 + rename"（§11 #14：Agent 可能正在读这些文件）。
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from ams.config import Config

PENDING_DIR_NAME = ".pending"


def skills_root(config: Config) -> Path:
    return config.agents_home_path / "skills"


def pending_root(config: Config) -> Path:
    return skills_root(config) / PENDING_DIR_NAME


def global_skill_dir(config: Config, name: str) -> Path:
    return skills_root(config) / name


def pending_skill_dir(config: Config, name: str) -> Path:
    return pending_root(config) / name


def project_skills_root(project_root: str | Path) -> Path:
    return Path(project_root) / ".agents" / "skills"


def project_skill_dir(project_root: str | Path, name: str) -> Path:
    return project_skills_root(project_root) / name


def atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)
