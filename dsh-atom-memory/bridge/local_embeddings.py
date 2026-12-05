"""可选的本地 ONNX 嵌入模型（默认候选 ``bge-small-zh-v1.5``）。

设计约束（说明书 §9.1、插件说明书 §13.4 的"开箱可用、降级不静默"）：

- **不引入新的硬依赖**：只有真正推理时才 ``import onnxruntime`` / ``numpy``
  （numpy 是 onnxruntime 的依赖）。分词器是纯 stdlib 的 WordPiece，只需要
  ``vocab.txt``，不装 ``tokenizers`` 包。
- **权重不随包分发**：按需下载到 ``~/.dsh/atom-memory/models/<model>/``，也可由用户
  手动放文件（离线/内网）。登记了 ``sha256`` 就强校验；未登记时把首次下载到的摘要
  写进 ``manifest.json``（TOFU），之后每次都按它校验。
- **惰性加载**：sidecar 每次 ``configure`` 都是新进程，模型必须在首次 ``embed`` 时才
  加载，否则每次重启都要多等几百毫秒到几秒。
- **维度对齐数据库**：AMS 的 ``embedding_dim`` 写死在 vec0 表与 float32 BLOB 里，
  所以模型输出按配置维度补零（余弦/L2 距离与原向量完全一致）而不是改库。

模型清单见 ``local_models.json``；新增模型只改那份 JSON。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

REGISTRY_NAME = "local_models.json"
MANIFEST_NAME = "manifest.json"
DEFAULT_MODEL_ID = "bge-small-zh-v1.5"
DEFAULT_CACHE_DIR = Path.home() / ".dsh" / "atom-memory" / "models"
CHUNK_SIZE = 1 << 20

_CLS_TOKEN = "[CLS]"
_SEP_TOKEN = "[SEP]"
_UNK_TOKEN = "[UNK]"
_MAX_CHARS_PER_WORD = 100


class LocalModelUnavailable(RuntimeError):
    """本地模型不可用。``reason`` 是给人看的一句话，``detail`` 是下一步动作。"""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(reason if not detail else f"{reason}（{detail}）")
        self.reason = reason
        self.detail = detail


# --------------------------------------------------------------------------- #
# 清单与下载源
# --------------------------------------------------------------------------- #

# 一个模型可以有多个下载源：同一份权重在不同镜像上的目录不同，但仓库内相对路径
# 相同，所以清单只记相对路径，下载时用 `{base}{path}` 拼出实际 URL。
# `auto` 会按清单顺序逐个尝试，因此默认配置下 Hugging Face 不通时会自动回退到魔搭。


@dataclass(frozen=True)
class LocalFile:
    """清单里的一个权重文件。"""

    target: str
    path: str
    url: str = ""
    sha256: str = ""
    artifact: str = ""
    #: 官方文件字节数。钉住它（并配合 sha256）就能在写盘前识别"下载源返回了网页"。
    bytes: int | None = None


@dataclass(frozen=True)
class LocalSource:
    """下载源：`{base}` 是仓库根目录，`{base}{path}` 才是文件 URL。"""

    source_id: str
    label: str
    base: str


@dataclass(frozen=True)
class LocalModelSpec:
    model_id: str
    dim: int
    max_tokens: int
    pooling: str
    normalize: bool
    license: str
    homepage: str
    sources: tuple[LocalSource, ...]
    files: tuple[LocalFile, ...]

    @classmethod
    def from_mapping(cls, model_id: str, raw: dict[str, Any]) -> "LocalModelSpec":
        files: list[LocalFile] = []
        for item in raw.get("files") or []:
            target = str(item.get("target") or "").strip()
            path = str(item.get("path") or "").strip()
            url = str(item.get("url") or "").strip()
            if not path and url:
                path = _path_from_url(url)
            if not target or not path:
                raise LocalModelUnavailable(f"清单条目 {model_id} 缺少文件定义")
            size = item.get("bytes")
            files.append(
                LocalFile(
                    target=target,
                    path=path,
                    url=url,
                    sha256=str(item.get("sha256") or "").lower(),
                    artifact=str(item.get("artifact") or ""),
                    bytes=int(size) if isinstance(size, int) and size > 0 else None,
                )
            )
        if not files:
            raise LocalModelUnavailable(f"清单条目 {model_id} 没有文件")
        sources = tuple(
            LocalSource(
                source_id=str(key),
                label=str((value or {}).get("label") or key),
                base=_normalize_base(str((value or {}).get("base") or "")),
            )
            for key, value in (raw.get("sources") or {}).items()
        )
        dim = int(raw.get("dim") or 0)
        if dim <= 0:
            raise LocalModelUnavailable(f"清单条目 {model_id} 的 dim 无效")
        return cls(
            model_id=model_id,
            dim=dim,
            max_tokens=int(raw.get("max_tokens") or 512),
            pooling=str(raw.get("pooling") or "cls").lower(),
            normalize=bool(raw.get("normalize", True)),
            license=str(raw.get("license") or "unknown"),
            homepage=str(raw.get("homepage") or ""),
            sources=sources,
            files=tuple(files),
        )

    def source_of(self, source_id: str) -> LocalSource | None:
        for source in self.sources:
            if source.source_id == source_id:
                return source
        return None


def _path_from_url(url: str) -> str:
    """从 `…/resolve/<rev>/onnx/model.onnx` 里取出仓库内相对路径。"""
    marker = "/resolve/"
    index = url.find(marker)
    if index < 0:
        return ""
    rest = url[index + len(marker) :]
    slash = rest.find("/")
    return rest[slash + 1 :] if slash >= 0 else ""


def _normalize_base(url: str) -> str:
    text = url.strip()
    if not text:
        return ""
    if not text.startswith(("http://", "https://")):
        raise LocalModelUnavailable(
            "下载源链接必须是 http(s) 地址",
            f"收到 {text}",
        )
    if text.endswith((".onnx", ".bin", ".txt", ".json")):
        raise LocalModelUnavailable(
            "下载源要填目录而不是文件",
            "例如 https://modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master/",
        )
    return text if text.endswith("/") else f"{text}/"


def registry_path() -> Path:
    return Path(__file__).with_name(REGISTRY_NAME)


def load_registry(path: str | Path | None = None) -> dict[str, LocalModelSpec]:
    file = Path(path) if path else registry_path()
    try:
        raw = json.loads(file.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise LocalModelUnavailable("本地模型清单不可读", f"{file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise LocalModelUnavailable("本地模型清单格式无效", str(file))
    return {str(key): LocalModelSpec.from_mapping(str(key), value) for key, value in raw.items()}


def spec_for(model_id: str, path: str | Path | None = None) -> LocalModelSpec:
    registry = load_registry(path)
    spec = registry.get(model_id)
    if spec is None:
        known = "、".join(sorted(registry)) or "（清单为空）"
        raise LocalModelUnavailable(f"未知的本地模型 {model_id}", f"可选：{known}")
    return spec


def resolve_sources(
    spec: LocalModelSpec,
    *,
    source: str = "auto",
    custom_base: str = "",
) -> list[LocalSource]:
    """把"下载源设置"翻译成有序的候选源列表。

    - ``auto``（默认）：清单里列出的全部源，按顺序尝试——Hugging Face 不通自然
      回退到魔搭，用户不用改配置；
    - 具体源名（如 ``modelscope``）：只试这一家；
    - ``custom``：只用设置里填的目录链接，配套内网镜像或本地文件服务器；
    - 给了 ``custom_base`` 时它排在最前面（显式覆盖优先）。
    """
    chosen = str(source or "auto").strip().lower() or "auto"
    custom = _normalize_base(str(custom_base or ""))
    if chosen == "auto":
        candidates = list(spec.sources)
        if custom:
            candidates.insert(0, LocalSource("custom", "自定义下载源", custom))
        if not candidates:
            raise LocalModelUnavailable(
                f"模型 {spec.model_id} 的清单没有下载源",
                "在 local_models.json 里补 sources，或在设置页填自定义下载链接",
            )
        return candidates
    if chosen == "custom":
        if not custom:
            raise LocalModelUnavailable(
                "已选择自定义下载源，但链接为空",
                "填入目录链接，例如 https://modelscope.cn/models/BAAI/bge-small-zh-v1.5/resolve/master/",
            )
        return [LocalSource("custom", "自定义下载源", custom)]
    known = spec.source_of(chosen)
    if known is None:
        options = "、".join(source.source_id for source in spec.sources) or "（清单未定义）"
        raise LocalModelUnavailable(f"未知的下载源 {chosen}", f"可选：auto、custom、{options}")
    if custom:
        return [LocalSource(chosen, known.label, custom)]
    return [known]


# --------------------------------------------------------------------------- #
# 权重下载
# --------------------------------------------------------------------------- #


def _http_get(url: str, timeout_s: float) -> bytes:
    request = urllib.request.Request(
        url, method="GET", headers={"Accept": "*/*", "User-Agent": "dsh-atom-memory"}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            content_type = response.headers.get("Content-Type", "")
            if "text/html" in content_type.lower():
                raise LocalModelUnavailable(
                    f"下载源返回了网页（{content_type}）",
                    f"{url}；下载源要填目录直链（…/resolve/<分支>/），不要填仓库网页",
                )
            chunks = []
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
    except LocalModelUnavailable:
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LocalModelUnavailable("下载本地模型失败", f"{url}: {exc}") from exc


#: 清单没钉字节数时的最低可接受大小：网页/错误页都远小于此。
_MIN_BYTES = {"model": 1_000_000, "vocab": 64}


def _content_problem(item: LocalFile, head: bytes) -> str:
    """看开头几个字节判断"这不是权重文件"，返回原因；空串表示没发现问题。

    - HTML（`<`、`<!doctype`）对模型和词表都算错；
    - 其余"文本形态"只用于 ONNX 权重：真正的 ONNX 是 protobuf，首字节是控制字符；
    - 词表本身就是文本、而且第一行常是 `[PAD]`，所以不能套用文本判定。
    """
    if not head:
        return ""
    stripped = head.lstrip()
    if stripped[:1] == b"<" or b"<!doctype" in head[:64].lower():
        return "HTML 页面"
    if item.artifact == "model" and (stripped[:1] in (b"{", b"[") or 0x20 <= head[0] <= 0x7E):
        return "文本内容"
    return ""


def validate_payload(item: LocalFile, payload: bytes, url: str, content_type: str = "") -> None:
    """写盘前判断"这真的是权重文件吗"。

    自定义下载源最常见的事故是把链接填成了仓库网页：服务端返回 200 + HTML，旧实现会
    照 TOFU 记一条摘要，直到推理时才炸 ``INVALID_PROTOBUF``。三层拒收：内容类型 →
    开头字节形态 → 字节数（清单钉死的值，或 artifact 的最低值）。内容判定排在大小之前，
    这样"网页"会报成网页，而不是含糊的"文件太小"。
    """
    lowered = (content_type or "").lower()
    if "text/html" in lowered or "application/json" in lowered:
        raise LocalModelUnavailable(
            f"{item.target} 的响应是 {content_type}，不是文件",
            f"{url}；下载源要填目录直链（…/resolve/<分支>/），不要填仓库网页",
        )
    if not payload:
        raise LocalModelUnavailable(f"{item.target} 下载到的内容为空", url)
    head = payload[:512]
    problem = _content_problem(item, head)
    if problem:
        raise LocalModelUnavailable(
            f"{item.target} 收到的是{problem}，不是权重文件",
            f"首字节 0x{payload[0]:02x}，开头为 {head[:60]!r}；{url}",
        )
    if item.bytes and len(payload) != item.bytes:
        raise LocalModelUnavailable(
            f"{item.target} 大小是 {len(payload)} 字节，与清单登记的 {item.bytes} 不符",
            f"{url}；该地址可能返回了错误页",
        )
    expected = item.bytes or _MIN_BYTES.get(item.artifact, 1_000)
    if len(payload) < expected:
        hint = (
            f"期望 {item.bytes} 字节"
            if item.bytes
            else f"至少 {expected} 字节（{item.artifact} 的常识下限）"
        )
        raise LocalModelUnavailable(
            f"{item.target} 只有 {len(payload)} 字节，{hint}",
            f"{url}；该地址很可能返回的是网页或错误页",
        )

def _atomic_write(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    temporary.write_bytes(payload)
    temporary.replace(target)


def _digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class LocalModelStore:
    """``<root>/<model_id>/`` 下的权重文件，外加 ``manifest.json`` 记录摘要与来源。"""

    def __init__(
        self,
        root: str | Path,
        *,
        allow_download: bool = True,
        timeout_s: float = 300.0,
        fetch: Callable[[str, float], bytes] | None = None,
    ) -> None:
        self.root = Path(root).expanduser()
        self.allow_download = allow_download
        self.timeout_s = timeout_s
        self._fetch = fetch or _http_get

    def directory(self, spec: LocalModelSpec) -> Path:
        return self.root / spec.model_id

    def _manifest(self, directory: Path) -> dict[str, Any]:
        try:
            raw = json.loads((directory / MANIFEST_NAME).read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        return raw if isinstance(raw, dict) else {}

    def _ready(self, path: Path, item: LocalFile, manifest: dict[str, Any]) -> bool:
        """权重文件是否就绪。

        清单里登记了 ``sha256`` 就每次强校验（供应链可固定）；没登记时按 ``manifest.json``
        记录的字节数判断——sidecar 每次启动都会重新 configure，不该为百兆权重反复算哈希。
        用户手动放进来的文件没有 manifest 记录，存在即视为就绪。
        """
        if not path.is_file():
            return False
        size = path.stat().st_size
        if item.bytes and size != item.bytes:
            return False
        if item.sha256:
            return _digest(path) == item.sha256
        record = manifest.get(item.target) or {}
        expected_size = record.get("bytes")
        if isinstance(expected_size, int) and size != expected_size:
            return False
        if size < _MIN_BYTES.get(item.artifact, 1_000):
            return False
        # 旧版把 404 页面当权重存下来过：开头像网页就当作未安装，下次自动重下。
        with path.open("rb") as handle:
            if _content_problem(item, handle.read(512)):
                return False
        return True

    def installed(self, spec: LocalModelSpec) -> bool:
        directory = self.directory(spec)
        manifest = self._manifest(directory)
        return all(self._ready(directory / item.target, item, manifest) for item in spec.files)

    def missing(self, spec: LocalModelSpec) -> list[str]:
        directory = self.directory(spec)
        manifest = self._manifest(directory)
        return [
            item.target
            for item in spec.files
            if not self._ready(directory / item.target, item, manifest)
        ]

    def active_source(self, spec: LocalModelSpec) -> str:
        """上次成功下载用的源（没有记录时为空）。"""
        return str(self._manifest(self.directory(spec)).get("_source") or "")

    def status(self, spec: LocalModelSpec, sources: Sequence[LocalSource] | None = None) -> dict[str, Any]:
        directory = self.directory(spec)
        candidates = list(sources) if sources is not None else list(spec.sources)
        return {
            "model_id": spec.model_id,
            "installed": self.installed(spec),
            "missing": self.missing(spec),
            "path": str(directory),
            "dim": spec.dim,
            "max_tokens": spec.max_tokens,
            "license": spec.license,
            "homepage": spec.homepage,
            "allow_download": self.allow_download,
            "pinned": all(bool(item.sha256) for item in spec.files),
            "sources": [
                {"source_id": source.source_id, "label": source.label, "base": source.base}
                for source in candidates
            ],
            "active_source": self.active_source(spec),
        }

    def ensure(self, spec: LocalModelSpec, sources: Sequence[LocalSource] | None = None) -> Path:
        """返回已就绪的模型目录；必要时按候选源顺序下载、校验并补写 ``manifest.json``。"""
        directory = self.directory(spec)
        if self.installed(spec):
            return directory
        if not self.allow_download:
            raise LocalModelUnavailable(
                f"本地模型 {spec.model_id} 未安装",
                f"已禁用下载；请把权重放到 {directory} 或允许下载",
            )
        candidates = list(sources) if sources is not None else list(spec.sources)
        if not candidates:
            raise LocalModelUnavailable(
                f"模型 {spec.model_id} 没有可用的下载源",
                "在设置页填自定义下载链接，或改 local_models.json",
            )
        directory.mkdir(parents=True, exist_ok=True)
        attempts: list[str] = []
        for source in candidates:
            try:
                self._download(spec, directory, source)
            except LocalModelUnavailable as exc:
                attempts.append(f"{source.label}（{source.base}）：{exc.reason} {exc.detail}".strip())
                continue
            return directory
        raise LocalModelUnavailable(
            f"从所有下载源都下载失败（{len(candidates)} 个）",
            "；".join(attempts)
            + "。下载源要填到 …/resolve/<分支>/ 这一级目录（不是仓库网页）；"
            + "国内推荐选「HF 镜像」，或用设置页的自定义下载链接指向自己的镜像",
        )

    def _download(self, spec: LocalModelSpec, directory: Path, source: LocalSource) -> None:
        manifest = self._manifest(directory)
        recorded = dict(manifest)
        for item in spec.files:
            target = directory / item.target
            if self._ready(target, item, manifest):
                continue
            url = item.url if (source.source_id == "default" and item.url) else f"{source.base}{item.path}"
            payload = self._fetch(url, self.timeout_s)
            validate_payload(item, payload, url)
            digest = hashlib.sha256(payload).hexdigest()
            if item.sha256 and digest != item.sha256:
                raise LocalModelUnavailable(
                    f"本地模型文件 {item.target} 校验失败",
                    f"期望 {item.sha256}，实得 {digest}",
                )
            _atomic_write(target, payload)
            recorded[item.target] = {
                "sha256": digest,
                "url": url,
                "bytes": len(payload),
                "source": source.source_id,
            }
        recorded["_source"] = source.source_id
        (directory / MANIFEST_NAME).write_text(
            json.dumps(recorded, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

# --------------------------------------------------------------------------- #
# WordPiece 分词（BERT basic tokenizer 的等价实现）
# --------------------------------------------------------------------------- #


def _is_whitespace(char: str) -> bool:
    return char in " \t\n\r" or unicodedata.category(char) == "Zs"


def _is_control(char: str) -> bool:
    if char in "\t\n\r":
        return False
    return unicodedata.category(char).startswith("C")


def _is_punctuation(char: str) -> bool:
    code = ord(char)
    if 33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96 or 123 <= code <= 126:
        return True
    return unicodedata.category(char).startswith("P")


def _is_cjk(code: int) -> bool:
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B920 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
        or 0x2F800 <= code <= 0x2FA1F
    )


_ACCENTS = re.compile(r"[\u0300-\u036f]")


def _strip_accents(text: str) -> str:
    return _ACCENTS.sub("", unicodedata.normalize("NFD", text))


def basic_tokenize(text: str, *, do_lower_case: bool = True) -> list[str]:
    """BERT ``BasicTokenizer``：清控制符、切标点、CJK 逐字切分。"""
    pieces: list[str] = []
    current: list[str] = []
    for char in text:
        if char == "\ufffd" or ord(char) == 0 or _is_control(char):
            continue
        if _is_whitespace(char):
            if current:
                pieces.append("".join(current))
                current = []
            continue
        if _is_punctuation(char) or _is_cjk(ord(char)):
            if current:
                pieces.append("".join(current))
                current = []
            pieces.append(char)
            continue
        current.append(char)
    if current:
        pieces.append("".join(current))
    normalized = [piece.lower() if do_lower_case else piece for piece in pieces]
    return [_strip_accents(piece) for piece in normalized if piece]


class WordPieceTokenizer:
    """纯 stdlib 的 WordPiece：贪婪最长匹配，未知词退回 ``[UNK]``。"""

    def __init__(self, vocab: dict[str, int], *, do_lower_case: bool = True) -> None:
        self.vocab = vocab
        self.do_lower_case = do_lower_case
        self.unk_id = vocab.get(_UNK_TOKEN, 100)
        self.cls_id = vocab.get(_CLS_TOKEN, 101)
        self.sep_id = vocab.get(_SEP_TOKEN, 102)
        self._max_token_chars = max((len(token) for token in vocab), default=1)

    @classmethod
    def from_file(cls, path: str | Path, *, do_lower_case: bool = True) -> "WordPieceTokenizer":
        vocab: dict[str, int] = {}
        try:
            lines = Path(path).read_text("utf-8").splitlines()
        except OSError as exc:
            raise LocalModelUnavailable("词表不可读", f"{path}: {exc}") from exc
        for index, line in enumerate(lines):
            token = line.strip()
            if token:
                vocab[token] = index
        if not vocab:
            raise LocalModelUnavailable("词表为空", str(path))
        return cls(vocab, do_lower_case=do_lower_case)

    def _wordpiece(self, word: str) -> list[int]:
        if len(word) > _MAX_CHARS_PER_WORD:
            return [self.unk_id]
        ids: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            piece_id = None
            while start < end:
                piece = word[start:end]
                if start > 0:
                    piece = f"##{piece}"
                if piece in self.vocab:
                    piece_id = self.vocab[piece]
                    break
                end -= 1
            if piece_id is None:
                return [self.unk_id]
            ids.append(piece_id)
            start = end
        return ids

    def token_ids(self, text: str, *, max_tokens: int = 512) -> list[int]:
        budget = max(1, int(max_tokens) - 2)
        ids: list[int] = []
        for word in basic_tokenize(text, do_lower_case=self.do_lower_case):
            for token_id in self._wordpiece(word):
                if len(ids) >= budget:
                    return ids
                ids.append(token_id)
        return ids

    def encode(self, text: str, *, max_tokens: int = 512) -> list[int]:
        return [self.cls_id, *self.token_ids(text, max_tokens=max_tokens), self.sep_id]

    def encode_batch(self, texts: Sequence[str], *, max_tokens: int = 512) -> tuple[list[list[int]], list[list[int]]]:
        """右填充到本批最长长度，返回 ``(input_ids, attention_mask)``。"""
        encoded = [self.encode(text, max_tokens=max_tokens) for text in texts]
        width = max((len(ids) for ids in encoded), default=1)
        padding = max(self.vocab.get("[PAD]", 0), 0)
        input_ids: list[list[int]] = []
        masks: list[list[int]] = []
        for ids in encoded:
            gap = width - len(ids)
            input_ids.append(list(ids) + [padding] * gap)
            masks.append([1] * len(ids) + [0] * gap)
        return input_ids, masks


# --------------------------------------------------------------------------- #
# 池化 / 归一化 / 维度对齐
# --------------------------------------------------------------------------- #


def pool(hidden: Sequence[Sequence[float]], *, mode: str = "cls") -> list[float]:
    """把 token 级隐状态压成一个向量：``cls`` 取首 token，``mean`` 取平均。"""
    if not hidden:
        raise LocalModelUnavailable("模型没有输出 token 级隐状态")
    if mode == "mean":
        width = len(hidden[0])
        return [sum(row[index] for row in hidden) / len(hidden) for index in range(width)]
    return list(hidden[0])


def l2_normalize(vector: Sequence[float]) -> list[float]:
    norm = sum(value * value for value in vector) ** 0.5
    if not norm:
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def fit_dim(vector: Sequence[float], dim: int) -> list[float]:
    """对齐 AMS 的 ``embedding_dim``。

    补零不改变余弦相似度/内积/L2 距离，所以既能喂给 float32 BLOB + vec0，
    也不必为换模型改库；模型维度大于配置维度时截断后重新归一化。
    """
    if dim <= 0:
        raise LocalModelUnavailable("embedding_dim 必须为正整数")
    if len(vector) == dim:
        return list(vector)
    if len(vector) < dim:
        return [*vector, *[0.0] * (dim - len(vector))]
    return l2_normalize(list(vector)[:dim])


# --------------------------------------------------------------------------- #
# 推理
# --------------------------------------------------------------------------- #


def _onnx_session(model_path: Path) -> Callable[[list[list[int]], list[list[int]]], list]:
    """真实推理：只在第一次 ``embed`` 时才会走到这里。"""
    try:
        import onnxruntime  # noqa: PLC0415 - 可选依赖，惰性导入
    except ImportError as exc:  # pragma: no cover - 环境相关
        raise LocalModelUnavailable(
            "本地模型需要 onnxruntime",
            "在设置页点「检查并安装依赖」，或改用端点配置向量模型",
        ) from exc
    import numpy as np  # noqa: PLC0415 - onnxruntime 的依赖

    session = onnxruntime.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    input_names = {item.name for item in session.get_inputs()}

    def run(input_ids: list[list[int]], attention_mask: list[list[int]]) -> list:
        feeds = {
            "input_ids": np.asarray(input_ids, dtype=np.int64),
            "attention_mask": np.asarray(attention_mask, dtype=np.int64),
        }
        if "token_type_ids" in input_names:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"])
        outputs = session.run(None, feeds)
        # 导出可能是 last_hidden_state，也可能已经是 sentence_embedding。
        return outputs[0].tolist()

    return run


class LocalOnnxEmbeddings:
    """``EmbeddingProvider`` 的本地实现（同端点实现一样：``dim`` + ``embed()``）。"""

    def __init__(
        self,
        spec: LocalModelSpec,
        directory: str | Path,
        *,
        dim: int,
        session: Callable[[list[list[int]], list[list[int]]], list] | None = None,
    ) -> None:
        self.spec = spec
        self.directory = Path(directory)
        self.dim = int(dim)
        self._session = session
        self._tokenizer: WordPieceTokenizer | None = None

    # -- 生命周期 ----------------------------------------------------------

    def _vocab_file(self) -> Path:
        for item in self.spec.files:
            if item.artifact == "vocab" or item.target.endswith("vocab.txt"):
                return self.directory / item.target
        raise LocalModelUnavailable(f"本地模型 {self.spec.model_id} 缺少词表")

    def _model_file(self) -> Path:
        for item in self.spec.files:
            if item.artifact == "model" or item.target.endswith(".onnx"):
                return self.directory / item.target
        raise LocalModelUnavailable(f"本地模型 {self.spec.model_id} 缺少 ONNX 权重")

    def tokenizer(self) -> WordPieceTokenizer:
        if self._tokenizer is None:
            self._tokenizer = WordPieceTokenizer.from_file(self._vocab_file())
        return self._tokenizer

    def session(self) -> Callable[[list[list[int]], list[list[int]]], list]:
        if self._session is None:
            self._session = _onnx_session(self._model_file())
        return self._session

    def describe(self) -> dict[str, Any]:
        return {
            "kind": f"local:{self.spec.model_id}",
            "model_id": self.spec.model_id,
            "model_dim": self.spec.dim,
            "dim": self.dim,
            "max_tokens": self.spec.max_tokens,
            "pooling": self.spec.pooling,
            "license": self.spec.license,
            "homepage": self.spec.homepage,
            "sources": [item.source_id for item in self.spec.sources],
            "path": str(self.directory),
        }

    # -- 编码 --------------------------------------------------------------

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        tokenizer = self.tokenizer()
        input_ids, attention_mask = tokenizer.encode_batch(
            [str(text) for text in texts], max_tokens=self.spec.max_tokens
        )
        raw = self.session()(input_ids, attention_mask)
        vectors: list[list[float]] = []
        for index, _ in enumerate(texts):
            hidden = raw[index]
            # 部分导出直接给 sentence_embedding（二维），此时不需要再池化。
            if hidden and not isinstance(hidden[0], (list, tuple)):
                vector = list(hidden)
            else:
                vector = pool(hidden, mode=self.spec.pooling)
            if self.spec.normalize and isinstance(vector[0], float):
                vector = l2_normalize(vector)
            vectors.append(fit_dim(vector, self.dim))
        return vectors


def local_model_status(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: str | Path,
    allow_download: bool = True,
    source: str = "auto",
    custom_base: str = "",
    registry: str | Path | None = None,
) -> dict[str, Any]:
    """本地模型的安装状态：设置页与健康检查用，**不触发下载**。

    下载源填错（未知源名、链接不是 http(s)）不该让状态面板整个失败，所以这里把
    解析错误放进 ``source_error``，候选源退回清单默认。
    """
    spec = spec_for(model_id, registry)
    store = LocalModelStore(cache_dir, allow_download=allow_download)
    try:
        sources = resolve_sources(spec, source=source, custom_base=custom_base)
        error = ""
    except LocalModelUnavailable as exc:
        sources = list(spec.sources)
        error = str(exc)
    status = store.status(spec, sources)
    status["available_sources"] = [
        {"source_id": candidate.source_id, "label": candidate.label} for candidate in spec.sources
    ]
    status["source"] = str(source or "auto")
    status["source_url"] = str(custom_base or "")
    status["source_error"] = error
    return status