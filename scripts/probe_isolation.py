"""Do the AMS hooks enforce G2 isolation at startup, or only when the side LLM is used?

The bundle activation check found the server answering ``initialize`` normally while the side
LLM endpoint and the session endpoint were identical. That is only a problem if the collision
never surfaces, so this asks the question directly: run the server with a colliding session
endpoint and call a hook that needs the side LLM.

Run: python scripts/probe_isolation.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAME = "http://192.168.0.86:8888/v1"


def run(env_extra: dict[str, str], calls: list[dict]) -> tuple[int, list[dict], str]:
    """Start the server, run ``calls`` after initialize, and collect the replies."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("AMS_") and not any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET"))
    }
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT / "src")})
    env.update(env_extra)

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "probe.sqlite3"
        frames = [
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "probe", "version": "0"},
                },
            },
            {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
        ]
        for index, call in enumerate(calls, start=2):
            frames.append({"jsonrpc": "2.0", "id": index, "method": "tools/call", "params": call})
        stdin = "\n".join(json.dumps(frame, ensure_ascii=False) for frame in frames) + "\n"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "ams.mcp_server",
                "--db",
                str(db),
                "--allow-write",
                "--tools",
                "hook_remember",
                "--log-level",
                "WARNING",
            ],
            input=stdin.encode("utf-8"),
            capture_output=True,
            env=env,
            timeout=120,
        )

    replies: list[dict] = []
    for line in proc.stdout.decode("utf-8", "replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            replies.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return proc.returncode, replies, proc.stderr.decode("utf-8", "replace")


def payload(reply: dict) -> dict:
    """The tool's own payload: AMS reports a refused call as a result, not a JSON-RPC error."""
    if "error" in reply:
        return reply["error"]
    result = reply.get("result") or {}
    blocks = result.get("content") or []
    for block in blocks:
        if block.get("type") == "text":
            try:
                return json.loads(block["text"])
            except (json.JSONDecodeError, KeyError):
                return {"text": block.get("text")}
    return result


def is_refused(reply: dict) -> bool:
    body = payload(reply)
    return isinstance(body, dict) and bool(body.get("error"))


def names_isolation(reply: dict) -> bool:
    text = json.dumps(payload(reply), ensure_ascii=False).lower()
    return "must differ" in text or "isolation" in text


def show(label: str, code: int, replies: list[dict], stderr: str) -> None:
    print(f"\n{label}")
    print(f"  exit: {code}")
    for reply in replies:
        if "result" in reply:
            body = json.dumps(payload(reply), ensure_ascii=False)
            print(f"  id={reply['id']} result: {body[:200]}")
        else:
            print(f"  id={reply['id']} error: {json.dumps(reply.get('error'), ensure_ascii=False)[:220]}")
    if stderr.strip():
        print(f"  stderr: {stderr.strip()[-400:]}")


REMEMBER = {
    "name": "hook_remember",
    "arguments": {"project": "probe", "session_id": "iso0001", "instruction": "记住：窗口定在周四"},
}


def main() -> int:
    base = {
        "AMS_SIDE_LLM_ENDPOINT": SAME,
        "AMS_SIDE_LLM_MODEL": "deepseek-v4.1-flash",
        "AMS_SIDE_LLM_API_KEY": "unused-for-isolation-check",
    }

    # 1. A colliding session endpoint: isolation must be refused when the side LLM is used.
    colliding = {**base, "AMS_SESSION_LLM_ENDPOINT": SAME}
    code, replies, stderr = run(colliding, [REMEMBER])
    show("colliding session endpoint — hook_remember", code, replies, stderr)
    calls = [reply for reply in replies if reply.get("id") == 2]
    refused = all(is_refused(reply) for reply in calls) and bool(calls)
    isolation_named = any(names_isolation(reply) for reply in calls)
    print(f"  => refused: {refused}; names isolation: {isolation_named}")

    # 2. Declared on a *different* host: the same call must get past isolation.
    distinct = {**base, "AMS_SESSION_LLM_ENDPOINT": "http://192.168.0.99:9999/v1"}
    code, replies, stderr = run(distinct, [REMEMBER])
    show("distinct session endpoint — hook_remember", code, replies, stderr)
    passes_isolation = any(
        not names_isolation(reply) for reply in replies if reply.get("id") == 2
    )
    print(f"  => isolation passed: {passes_isolation}")

    ok = refused and isolation_named and passes_isolation
    print(f"\n{'all checks passed' if ok else 'CHECKS FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())