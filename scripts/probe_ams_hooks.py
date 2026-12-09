"""Drive AMS's hook surface over a real stdio MCP session.

The unit tests call ``McpServer.handle`` in-process, which proves the handlers but not the
thing the DSH plugin actually depends on: two separate processes on one database, one
read-only and one narrowed to the two hook writes, talking newline-delimited JSON-RPC over
pipes with the side LLM reached through the environment.

A stub OpenAI-compatible endpoint is started in this process so extraction and
summarisation are deterministic and free. Nothing here is a substitute for the pytest
suite — it is the integration check the suite cannot make without spawning Python.

Usage::

    python scripts/probe_ams_hooks.py [--keep]
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

EXTRACT_REPLY = {
    "facts": [
        {"statement": "部署窗口定在周四晚八点", "fact_type": "plan", "attributed_to": "user"},
        {"statement": "回滚脚本不覆盖数据库迁移", "fact_type": "risk", "attributed_to": "user"},
    ]
}
NOTE_REPLY = """## 进展
迁移脚本拆成两步：先加列，再后台回填。

## 决定
回填失败从最后一批续跑，不重来全量。

## 坑与修正
无

## 悬而未决
回填任务在只读副本上的锁等待未验证。

## 下一步
补一个回填失败恢复的用例。
"""


class _StubLlm(BaseHTTPRequestHandler):
    """Answers chat completions with a scripted body, keyed on the purpose in the prompt."""

    calls: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler's protocol
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = body.get("messages", [])
        system = messages[0]["content"] if messages else ""
        kind = "extract" if "原子事实" in system else "summarise"
        type(self).calls.append({"kind": kind, "model": body.get("model")})
        content = json.dumps(EXTRACT_REPLY, ensure_ascii=False) if kind == "extract" else NOTE_REPLY
        payload = json.dumps(
            {
                "model": body.get("model", "stub"),
                "choices": [{"message": {"content": content}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            },
            ensure_ascii=False,
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args: object) -> None:
        """Silence: the stub's access log is noise in this output."""


class McpProcess:
    """One AMS MCP server over stdio, with the framing a client needs."""

    def __init__(
        self,
        name: str,
        db: Path,
        *,
        allow_write: bool,
        tools: tuple[str, ...] = (),
        env: dict[str, str] | None = None,
    ) -> None:
        argv = [
            sys.executable,
            "-m",
            "ams.mcp_server",
            "--db",
            str(db),
            "--log-level",
            "WARNING",
        ]
        if allow_write:
            argv.append("--allow-write")
        if tools:
            argv.extend(["--tools", ",".join(tools)])
        child_env = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("AMS_", "PYTHON"))
        }
        child_env.update({"PYTHONPATH": str(SRC), "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
        child_env.update(env or {})
        self.name = name
        self.proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=child_env,
            cwd=str(ROOT),
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.notes: list[str] = []
        self.next_id = 0
        threading.Thread(target=self._pump, daemon=True).start()
        threading.Thread(target=self._drain_errors, daemon=True).start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def _drain_errors(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.notes.append(line.rstrip())

    def request(self, method: str, params: dict | None = None) -> dict:
        self.next_id += 1
        frame = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            frame["params"] = params
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(frame, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        # Skip notifications: a strict client only reads frames carrying its id.
        while True:
            line = self.lines.get(timeout=120)
            if line is None:
                raise RuntimeError(f"{self.name}: server closed stdout. stderr:\n" + "\n".join(self.notes))
            decoded = json.loads(line)
            if decoded.get("id") == self.next_id:
                return decoded

    def notify(self, method: str, params: dict | None = None) -> None:
        frame: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            frame["params"] = params
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(frame, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def handshake(self) -> dict:
        opened = self.request(
            "initialize",
            {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "probe", "version": "0"}},
        )
        self.notify("notifications/initialized")
        return opened

    def tool_names(self) -> list[str]:
        listed = self.request("tools/list", {})
        return [tool["name"] for tool in listed["result"]["tools"]]

    def call(self, name: str, arguments: dict) -> dict:
        answer = self.request("tools/call", {"name": name, "arguments": arguments})
        if "error" in answer:
            raise RuntimeError(f"{self.name}: {name} -> {answer['error']}")
        result = answer["result"]
        payload = result.get("structuredContent")
        if payload is None:
            text = "".join(block.get("text", "") for block in result.get("content", []))
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = text
        if result.get("isError"):
            raise RuntimeError(f"{self.name}: {name} reported a tool error: {payload}")
        return payload

    def close(self) -> int:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        return self.proc.wait(timeout=30)


def main(argv: list[str]) -> int:
    keep = "--keep" in argv
    workdir = Path(tempfile.mkdtemp(prefix="ams-hook-probe-"))
    db = workdir / "probe.sqlite3"

    stub = ThreadingHTTPServer(("127.0.0.1", 0), _StubLlm)
    threading.Thread(target=stub.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{stub.server_address[1]}/v1"
    print(f"stub side LLM at {endpoint}")
    print(f"database at {db}")

    llm_env = {
        "AMS_SIDE_LLM_ENDPOINT": endpoint,
        "AMS_SIDE_LLM_MODEL": "stub-extractor",
        # The session model's endpoint, declared so AMS can refuse to run on it.
        "AMS_SESSION_LLM_ENDPOINT": "http://192.168.0.86:8888/v1",
    }

    # The read server carries the whole read surface plus the two side-LLM halves; the write
    # server carries only the two hook writes, which is the capability split the plugin makes.
    reader = McpProcess("ams", db, allow_write=False, env=llm_env)
    writer = McpProcess(
        "ams-hooks",
        db,
        allow_write=True,
        tools=("hook_remember", "hook_checkpoint"),
        env=llm_env,
    )
    failures: list[str] = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        mark = "ok  " if condition else "FAIL"
        print(f"  [{mark}] {label}{f' — {detail}' if detail and not condition else ''}")
        if not condition:
            failures.append(label)

    try:
        for process in (reader, writer):
            opened = process.handshake()
            info = opened["result"]["serverInfo"]
            print(f"\n{process.name}: {info['name']} {info['version']} protocol={opened['result']['protocolVersion']}")

        print("\ntool surface")
        read_tools = reader.tool_names()
        write_tools = writer.tool_names()
        print(f"  reader: {read_tools}")
        print(f"  writer: {write_tools}")
        check("the read-only server never offers a write tool", "memory_forget" not in read_tools)
        check(
            "the write server offers exactly the two hook writes",
            write_tools == ["hook_remember", "hook_checkpoint"],
            str(write_tools),
        )
        check("memory_forget is unreachable on the hook connection", "memory_forget" not in write_tools)

        print("\n记住 → hook_remember")
        instruction = "记住：部署窗口定在周四晚八点；回滚脚本不覆盖数据库迁移。"
        remembered = writer.call(
            "hook_remember",
            {
                "project": "probe-project",
                "session_id": "probe0001",
                "instruction": instruction,
                "at": "2026-12-09T10:00:00Z",
            },
        )
        print(f"  stored: {[entry['statement'] for entry in remembered['stored']]}")
        check("two facts were stored", len(remembered["stored"]) == 2, str(remembered))
        check("the block id names the session", remembered["block_id"].startswith("probe000-t1-"))

        print("\ncompaction → hook_checkpoint")
        digest = (
            "**用户**：把迁移脚本拆成两步，先加列再回填。\n\n"
            "**助手**：拆好了，回填走后台任务，失败可以从最后一批续跑。"
        )
        checkpoint = writer.call(
            "hook_checkpoint",
            {
                "project": "probe-project",
                "session_id": "probe0001",
                "reason": "compaction",
                "digest": digest,
                "users": 4,
                "at": "2026-12-09T10:05:00Z",
            },
        )
        print(f"  signature: {checkpoint['signature']}")
        print(f"  blocks cited: {checkpoint['blocks']}")
        check("the note was written", bool(checkpoint["note_fact_id"]), str(checkpoint))
        check(
            "the signature names the session and reason",
            checkpoint["signature"] == "检查点 probe-project 会话probe0001 compaction 第4轮",
            checkpoint["signature"],
        )

        print("\nstartup → recall + next step (read-only server)")
        recalled = reader.call("memory_recall", {"query": "部署窗口 回填", "project": "probe-project"})
        print(f"  recalled facts: {recalled['facts']}")
        check("recall sees what the writer wrote", len(recalled["facts"]) >= 2, str(recalled["facts"]))
        playbook = reader.call("memory_next_step", {"project": "probe-project"})
        check("next step answers", isinstance(playbook, dict), str(playbook))

        print("\nisolation and capability")
        same = McpProcess(
            "ams-bad",
            db,
            allow_write=False,
            tools=("hook_summarise",),
            env={**llm_env, "AMS_SESSION_LLM_ENDPOINT": endpoint},
        )
        try:
            same.handshake()
            refused = same.call("hook_summarise", {"project": "p", "digest": "x"})
            check("a shared session endpoint is refused", False, str(refused))
        except RuntimeError as exc:
            check("a shared session endpoint is refused", "must differ" in str(exc), str(exc)[:200])
        finally:
            same.close()

        try:
            writer.call("memory_forget", {"fact_id": "f_whatever"})
            check("the hook server refuses a tool it does not serve", False)
        except RuntimeError as exc:
            check("the hook server refuses a tool it does not serve", "unknown tool" in str(exc), str(exc)[:160])

        check("every side-LLM call named its purpose", len(_StubLlm.calls) == 2, str(_StubLlm.calls))
        check("no call used the session model", all(call["model"] == "stub-extractor" for call in _StubLlm.calls))
    finally:
        for process in (reader, writer):
            try:
                process.close()
            except Exception as exc:  # noqa: BLE001 - a probe reports, it does not raise
                print(f"  ! {process.name} did not close cleanly: {exc}")
        stub.shutdown()

    import sqlite3

    with sqlite3.connect(db) as connection:
        calls = connection.execute("SELECT purpose, model, ok FROM llm_calls ORDER BY rowid").fetchall()
    print("\nllm_calls ledger")
    for purpose, model, ok in calls:
        print(f"  {purpose:<20} {model:<18} ok={ok}")
    check("both side-LLM calls were recorded as successful", len(calls) == 2 and all(row[2] for row in calls))

    print(f"\n{'FAILED: ' + ', '.join(failures) if failures else 'all checks passed'}")
    if not keep:
        import shutil

        shutil.rmtree(workdir, ignore_errors=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))