"""本地 ONNX 嵌入模型：分词、池化、维度对齐、下载校验与 provider 接线。

这些测试不需要 onnxruntime 或真实权重：推理入口注入一个 ``session``，下载入口注入
一个 ``fetch``，被验证的是"主机侧如何处理每一种回答"，与真实后端隔离。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

BRIDGE = Path(__file__).resolve().parents[1] / "dsh-atom-memory" / "bridge"
if str(BRIDGE) not in sys.path:
    sys.path.insert(0, str(BRIDGE))

import local_embeddings as local  # noqa: E402
import providers  # noqa: E402

# 词表下标即 id：[PAD] [UNK] [CLS] [SEP] 的,记,忆,记忆,embed,##ding,##s
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "的", "记", "忆", "记忆", "embed", "##ding", "##s"]


def vocab_text() -> str:
    return "\n".join(VOCAB) + "\n"


def tokenizer() -> local.WordPieceTokenizer:
    return local.WordPieceTokenizer({token: index for index, token in enumerate(VOCAB)})


# 合法载荷的样子：ONNX 是 protobuf（首字节控制字符）且过百万字节；词表是文本。
MODEL_PAYLOAD = b"\x08\x06" + b"\x00" * 1_000_000
VOCAB_PAYLOAD = vocab_text().encode("utf-8") * 4
TAMPERED_PAYLOAD = b"\x08\x06tampered" + b"\x00" * 1_000_000
HTML_PAYLOAD = b'<!DOCTYPE html>\n<html lang="zh-CN"><head><title>404</title>' * 80


# --------------------------------------------------------------------------- #
# 分词
# --------------------------------------------------------------------------- #


def test_basic_tokenizer_splits_cjk_per_char_and_keeps_words() -> None:
    assert local.basic_tokenize("记忆 embedding!") == ["记", "忆", "embedding", "!"]
    assert local.basic_tokenize("  Embedding  ") == ["embedding"]
    # 全角标点与大小写都按 BERT 的 basic tokenizer 处理
    assert local.basic_tokenize("A，B") == ["a", "，", "b"]


def test_wordpiece_uses_continuation_pieces() -> None:
    wp = tokenizer()
    assert wp.token_ids("embedding") == [8, 9]
    assert wp.token_ids("记忆") == [5, 6]
    assert wp.token_ids("zzz") == [1]
    assert wp.token_ids("a" * 101) == [1]


def test_encode_wraps_with_cls_and_sep_and_truncates() -> None:
    wp = tokenizer()
    assert wp.encode("记忆") == [2, 5, 6, 3]
    assert wp.encode("记忆的记忆", max_tokens=3) == [2, 5, 3]


def test_encode_batch_right_pads_to_the_longest_text() -> None:
    input_ids, masks = tokenizer().encode_batch(["记忆", "记"], max_tokens=8)
    assert len(input_ids[0]) == len(input_ids[1]) == 4
    assert masks == [[1, 1, 1, 1], [1, 1, 1, 0]]
    input_ids, masks = tokenizer().encode_batch(["记忆的", "记"], max_tokens=8)
    assert masks[0] == [1, 1, 1, 1, 1]
    assert masks[1] == [1, 1, 1, 0, 0]
    assert input_ids[1][-1] == 0


# --------------------------------------------------------------------------- #
# 池化 / 归一化 / 维度对齐
# --------------------------------------------------------------------------- #


def test_cls_and_mean_pooling() -> None:
    hidden = [[3.0, 4.0, 0.0], [100.0, 100.0, 100.0]]
    assert local.pool(hidden, mode="cls") == [3.0, 4.0, 0.0]
    assert local.pool(hidden, mode="mean") == [51.5, 52.0, 50.0]


def test_zero_padding_preserves_similarity_against_the_ams_dimension() -> None:
    vector = local.l2_normalize([3.0, 4.0, 0.0])
    padded = local.fit_dim(vector, 8)
    assert padded[:3] == vector
    assert padded[3:] == [0.0] * 5
    # 余弦不变：补零不改变方向，所以既能写进 float32 BLOB + vec0，也不必改库。
    other = local.l2_normalize([1.0, 0.0, 0.0])
    assert pytest.approx(sum(a * b for a, b in zip(padded, local.fit_dim(other, 8))), rel=1e-9) == pytest.approx(
        sum(a * b for a, b in zip(vector, other)), rel=1e-9
    )


def test_truncation_renormalizes() -> None:
    truncated = local.fit_dim([1.0, 1.0, 0.0, 0.0], 2)
    assert pytest.approx(truncated, rel=1e-9) == [0.7071067811865475, 0.7071067811865475]


# --------------------------------------------------------------------------- #
# 权重下载与校验
# --------------------------------------------------------------------------- #


def spec(tmp_path: Path, *, model_sha: str = "") -> local.LocalModelSpec:
    return local.LocalModelSpec(
        model_id="tiny",
        dim=3,
        max_tokens=8,
        pooling="cls",
        normalize=True,
        license="MIT",
        homepage="https://example.test/tiny",
        sources=(
            local.LocalSource("huggingface", "Hugging Face", "https://hf.example.test/tiny/"),
            local.LocalSource("modelscope", "魔搭 ModelScope", "https://ms.example.test/tiny/"),
        ),
        files=(
            local.LocalFile(target="model.onnx", path="onnx/model.onnx", sha256=model_sha, artifact="model"),
            local.LocalFile(target="vocab.txt", path="vocab.txt", artifact="vocab"),
        ),
    )

def test_download_writes_files_and_records_first_seen_digests(tmp_path: Path) -> None:
    payloads = {
        "https://hf.example.test/tiny/onnx/model.onnx": MODEL_PAYLOAD,
        "https://hf.example.test/tiny/vocab.txt": VOCAB_PAYLOAD,
    }
    calls: list[str] = []

    def fetch(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return payloads[url]

    store = local.LocalModelStore(tmp_path, fetch=fetch)
    target = spec(tmp_path)
    assert store.installed(target) is False
    directory = store.ensure(target)
    assert sorted(p.name for p in directory.iterdir()) == ["manifest.json", "model.onnx", "vocab.txt"]
    assert store.installed(target) is True

    manifest = __import__("json").loads((directory / "manifest.json").read_text("utf-8"))
    assert manifest["model.onnx"]["sha256"] == hashlib.sha256(MODEL_PAYLOAD).hexdigest()
    assert manifest["model.onnx"]["url"] == "https://hf.example.test/tiny/onnx/model.onnx"
    assert manifest["_source"] == "huggingface"
    assert store.active_source(target) == "huggingface"

    # 第二次不再下载，但仍按已记录的摘要校验。
    before = len(calls)
    store.ensure(target)
    assert len(calls) == before


def test_pinned_digest_mismatch_is_refused_before_the_file_lands(tmp_path: Path) -> None:
    store = local.LocalModelStore(tmp_path, fetch=lambda url, _timeout: TAMPERED_PAYLOAD)
    target = spec(tmp_path, model_sha="0" * 64)
    with pytest.raises(local.LocalModelUnavailable) as excinfo:
        store.ensure(target)
    assert "校验失败" in str(excinfo.value)
    assert not (tmp_path / "tiny" / "model.onnx").exists()


def test_disabled_download_reports_the_directory_to_fill(tmp_path: Path) -> None:
    store = local.LocalModelStore(tmp_path, allow_download=False)
    with pytest.raises(local.LocalModelUnavailable) as excinfo:
        store.ensure(spec(tmp_path))
    assert "已禁用下载" in excinfo.value.detail
    assert (tmp_path / "tiny").is_dir() is False


def test_a_corrupted_file_is_refetched(tmp_path: Path) -> None:
    payloads = {
        "https://hf.example.test/tiny/onnx/model.onnx": MODEL_PAYLOAD,
        "https://hf.example.test/tiny/vocab.txt": VOCAB_PAYLOAD,
    }
    calls: list[str] = []

    def fetch(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return payloads[url]

    store = local.LocalModelStore(tmp_path, fetch=fetch)
    target = spec(tmp_path)
    store.ensure(target)
    (tmp_path / "tiny" / "model.onnx").write_bytes(b"truncated")
    assert store.installed(target) is False
    assert store.status(target)["missing"] == ["model.onnx"]
    store.ensure(target)
    assert store.installed(target) is True
    assert calls.count("https://hf.example.test/tiny/onnx/model.onnx") == 2


def test_auto_falls_back_to_the_next_mirror(tmp_path: Path) -> None:
    """默认 auto：Hugging Face 连不上就换魔搭，用户不用改配置。"""
    payloads = {
        "https://ms.example.test/tiny/onnx/model.onnx": MODEL_PAYLOAD,
        "https://ms.example.test/tiny/vocab.txt": VOCAB_PAYLOAD,
    }
    calls: list[str] = []

    def fetch(url: str, _timeout: float) -> bytes:
        calls.append(url)
        if "hf.example.test" in url:
            raise local.LocalModelUnavailable("下载本地模型失败", f"{url}: connection reset")
        return payloads[url]

    store = local.LocalModelStore(tmp_path, fetch=fetch)
    target = spec(tmp_path)
    store.ensure(target)
    assert store.installed(target) is True
    assert store.active_source(target) == "modelscope"
    assert any("hf.example.test" in url for url in calls)
    assert any("ms.example.test" in url for url in calls)


def test_every_failure_is_reported_with_the_mirrors_tried(tmp_path: Path) -> None:
    store = local.LocalModelStore(
        tmp_path,
        fetch=lambda url, _timeout: (_ for _ in ()).throw(
            local.LocalModelUnavailable("下载本地模型失败", f"{url}: WinError 10060")
        ),
    )
    with pytest.raises(local.LocalModelUnavailable) as excinfo:
        store.ensure(spec(tmp_path))
    message = str(excinfo.value)
    assert "从所有下载源都下载失败（2 个）" in message
    assert "Hugging Face" in message and "魔搭 ModelScope" in message
    assert "WinError 10060" in message
    # 失败提示要指向下一步动作，而不是只丢一个 socket 错误。
    assert "自定义下载链接" in message


def test_auto_ignores_a_leftover_custom_url(tmp_path: Path) -> None:
    """填错又忘了清空的自定义链接不该在 auto 下排在第一位。"""
    target = spec(tmp_path)
    sources = local.resolve_sources(target, source="auto", custom_base="https://wrong.example.test/page/")
    assert [source.source_id for source in sources] == ["huggingface", "modelscope"]


def test_an_explicit_mirror_only_touches_that_mirror(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return MODEL_PAYLOAD

    store = local.LocalModelStore(tmp_path, fetch=fetch)
    target = spec(tmp_path)
    sources = local.resolve_sources(target, source="modelscope")
    assert [source.source_id for source in sources] == ["modelscope"]
    store.ensure(target, sources)
    assert calls and all("ms.example.test" in url for url in calls)


def test_unknown_or_incomplete_sources_are_explained(tmp_path: Path) -> None:
    target = spec(tmp_path)
    with pytest.raises(local.LocalModelUnavailable) as unknown:
        local.resolve_sources(target, source="nope")
    assert "未知的下载源" in str(unknown.value)
    assert "huggingface" in str(unknown.value)

    with pytest.raises(local.LocalModelUnavailable) as empty:
        local.resolve_sources(target, source="custom")
    assert "链接为空" in str(empty.value)


def test_a_custom_mirror_replaces_the_built_in_bases(tmp_path: Path) -> None:
    calls: list[str] = []

    def fetch(url: str, _timeout: float) -> bytes:
        calls.append(url)
        return MODEL_PAYLOAD

    store = local.LocalModelStore(tmp_path, fetch=fetch)
    target = spec(tmp_path)
    sources = local.resolve_sources(target, source="custom", custom_base="https://mirror.test/bge")
    assert [source.base for source in sources] == ["https://mirror.test/bge/"]
    store.ensure(target, sources)
    assert calls == [
        "https://mirror.test/bge/onnx/model.onnx",
        "https://mirror.test/bge/vocab.txt",
    ]


def test_a_custom_mirror_also_overrides_a_named_source(tmp_path: Path) -> None:
    target = spec(tmp_path)
    sources = local.resolve_sources(
        target,
        source="huggingface",
        custom_base="https://hf-proxy.example.test/tiny/",
    )
    assert [source.base for source in sources] == ["https://hf-proxy.example.test/tiny/"]


def test_custom_bases_are_validated(tmp_path: Path) -> None:
    target = spec(tmp_path)
    with pytest.raises(local.LocalModelUnavailable) as relative:
        local.resolve_sources(target, source="custom", custom_base="mirror.test/bge")
    assert "http(s)" in str(relative.value)

    with pytest.raises(local.LocalModelUnavailable) as file_url:
        local.resolve_sources(target, source="custom", custom_base="https://mirror.test/bge/model.onnx")
    assert "目录而不是文件" in str(file_url.value)


def test_status_lists_mirrors_and_survives_a_bad_source(tmp_path: Path) -> None:
    directory = tmp_path / "bge-small-zh-v1.5"
    directory.mkdir(parents=True)

    good = local.local_model_status(
        cache_dir=tmp_path,
        source="custom",
        custom_base="https://mirror.test/bge/",
    )
    assert good["installed"] is False
    assert good["sources"][0]["base"] == "https://mirror.test/bge/"
    assert [item["source_id"] for item in good["available_sources"]] == ["hf-mirror", "huggingface"]
    assert good["source_error"] == ""

    broken = local.local_model_status(cache_dir=tmp_path, source="nope")
    assert broken["source_error"]
    assert [item["source_id"] for item in broken["sources"]] == ["hf-mirror", "huggingface"]


def test_an_html_page_is_refused_instead_of_recorded_as_weights(tmp_path: Path) -> None:
    """自定义链接填成仓库网页时，服务端常常 200 + HTML——必须在落盘前挡住。"""
    store = local.LocalModelStore(tmp_path, fetch=lambda url, _timeout: HTML_PAYLOAD)
    with pytest.raises(local.LocalModelUnavailable) as excinfo:
        store.ensure(spec(tmp_path))
    message = str(excinfo.value)
    assert "HTML 页面" in message
    assert not list((tmp_path / "tiny").glob("*.onnx"))


def test_a_json_error_response_is_refused(tmp_path: Path) -> None:
    payload = b'{"Code": 404, "Message": "model not found"}' + b" " * 1_000_100
    store = local.LocalModelStore(tmp_path, fetch=lambda url, _timeout: payload)
    with pytest.raises(local.LocalModelUnavailable) as excinfo:
        store.ensure(spec(tmp_path))
    assert "文本内容" in str(excinfo.value)


def test_a_pinned_size_mismatch_is_refused(tmp_path: Path) -> None:
    target = spec(tmp_path)
    pinned = local.LocalModelSpec(
        model_id=target.model_id,
        dim=target.dim,
        max_tokens=target.max_tokens,
        pooling=target.pooling,
        normalize=target.normalize,
        license=target.license,
        homepage=target.homepage,
        sources=target.sources,
        files=(
            local.LocalFile(target="model.onnx", path="onnx/model.onnx", artifact="model", bytes=len(MODEL_PAYLOAD) + 1),
            local.LocalFile(target="vocab.txt", path="vocab.txt", artifact="vocab"),
        ),
    )
    store = local.LocalModelStore(tmp_path, fetch=lambda url, _timeout: MODEL_PAYLOAD)
    with pytest.raises(local.LocalModelUnavailable) as excinfo:
        store.ensure(pinned)
    assert "与清单登记的" in str(excinfo.value) or "期望" in str(excinfo.value)


def test_files_left_behind_by_an_older_version_are_detected(tmp_path: Path) -> None:
    """旧版把 404 页面存成了 model.onnx：状态必须报"未安装"，好让用户重下。"""
    directory = tmp_path / "tiny"
    directory.mkdir(parents=True)
    (directory / "model.onnx").write_bytes(HTML_PAYLOAD)
    (directory / "vocab.txt").write_bytes(VOCAB_PAYLOAD)
    store = local.LocalModelStore(tmp_path)
    assert store.installed(spec(tmp_path)) is False
    assert "model.onnx" in store.missing(spec(tmp_path))


# --------------------------------------------------------------------------- #
# provider
# --------------------------------------------------------------------------- #


def installed_embeddings(tmp_path: Path, session, *, dim: int = 5, pooling: str = "cls", normalize: bool = True):
    (tmp_path / "vocab.txt").write_text(vocab_text(), encoding="utf-8")
    (tmp_path / "model.onnx").write_bytes(b"stub")
    target = local.LocalModelSpec(
        model_id="tiny",
        dim=3,
        max_tokens=8,
        pooling=pooling,
        normalize=normalize,
        license="MIT",
        homepage="",
        sources=(local.LocalSource("huggingface", "Hugging Face", "https://hf.example.test/tiny/"),),
        files=(
            local.LocalFile(target="model.onnx", path="onnx/model.onnx", artifact="model"),
            local.LocalFile(target="vocab.txt", path="vocab.txt", artifact="vocab"),
        ),
    )
    return local.LocalOnnxEmbeddings(target, tmp_path, dim=dim, session=session)


def test_provider_pools_cls_normalizes_and_pads_to_the_ams_dimension(tmp_path: Path) -> None:
    seen = {}

    def session(input_ids, attention_mask):
        seen["ids"] = input_ids
        return [[[3.0, 4.0, 0.0], [100.0, 100.0, 100.0]]]

    embeddings = installed_embeddings(tmp_path, session, dim=5)
    vectors = embeddings.embed(["记忆"])
    assert seen["ids"] == [[2, 5, 6, 3]]
    assert pytest.approx(vectors[0], rel=1e-9) == [0.6, 0.8, 0.0, 0.0, 0.0]
    assert embeddings.describe()["kind"] == "local:tiny"


def test_provider_honours_mean_pooling_and_prepooled_exports(tmp_path: Path) -> None:
    mean = installed_embeddings(tmp_path, lambda ids, masks: [[[1.0, 1.0, 0.0], [3.0, 3.0, 0.0]]], dim=3, pooling="mean")
    assert pytest.approx(mean.embed(["记忆"])[0], rel=1e-9) == [0.7071067811865475, 0.7071067811865475, 0.0]

    prepooled = installed_embeddings(tmp_path, lambda ids, masks: [[0.0, 5.0, 0.0]], dim=3)
    assert pytest.approx(prepooled.embed(["记忆"])[0], rel=1e-9) == [0.0, 1.0, 0.0]


def test_provider_keeps_raw_values_when_normalization_is_off(tmp_path: Path) -> None:
    embeddings = installed_embeddings(tmp_path, lambda ids, masks: [[[2.0, 0.0, 0.0]]], dim=4, normalize=False)
    assert embeddings.embed(["记忆"])[0] == [2.0, 0.0, 0.0, 0.0]


# --------------------------------------------------------------------------- #
# build_providers 接线
# --------------------------------------------------------------------------- #


def toy_spec() -> local.LocalModelSpec:
    """清单没钉摘要的玩具模型：只用于"是否选中本地模型"的接线测试。"""
    return local.LocalModelSpec(
        model_id="bge-small-zh-v1.5",
        dim=3,
        max_tokens=8,
        pooling="cls",
        normalize=True,
        license="MIT",
        homepage="",
        sources=(local.LocalSource("huggingface", "Hugging Face", "https://hf.example.test/bge-small-zh-v1.5/"),),
        files=(
            local.LocalFile(target="model.onnx", path="onnx/model.onnx", artifact="model"),
            local.LocalFile(target="vocab.txt", path="vocab.txt", artifact="vocab"),
        ),
    )


def installed_dir(tmp_path: Path) -> Path:
    target = tmp_path / "bge-small-zh-v1.5"
    target.mkdir(parents=True)
    (target / "model.onnx").write_bytes(MODEL_PAYLOAD)
    (target / "vocab.txt").write_bytes(VOCAB_PAYLOAD)
    return tmp_path


def test_endpoint_wins_over_a_local_model(tmp_path: Path) -> None:
    _side, embeddings, facts = providers.build_providers(
        {
            "embedding": {"endpoint": "https://api.example.com/v1", "dim": 1024},
            "local_embedding": {"dir": str(installed_dir(tmp_path))},
        }
    )
    assert facts["embedding"] == "openai"
    assert facts["degraded"] == ["side_llm"]
    assert not isinstance(embeddings, local.LocalOnnxEmbeddings)


def test_an_installed_local_model_becomes_the_default(tmp_path: Path, monkeypatch) -> None:
    # 真实清单钉了官方 24 MB 权重的摘要，玩具仓库过不了校验；这里换成不钉摘要的 spec。
    monkeypatch.setattr(providers, "spec_for", lambda model_id, registry=None: toy_spec())
    _side, embeddings, facts = providers.build_providers(
        {"embedding": {"dim": 1024}, "local_embedding": {"dir": str(installed_dir(tmp_path))}}
    )
    assert facts["embedding"] == "local:bge-small-zh-v1.5"
    assert facts["embedding_dim"] == 1024
    assert facts["embedding_detail"] == ""
    assert "embedding" not in facts["degraded"]
    assert embeddings.dim == 1024


def test_a_missing_local_model_degrades_with_a_reason(tmp_path: Path) -> None:
    _side, embeddings, facts = providers.build_providers(
        {"embedding": {"dim": 1024}, "local_embedding": {"dir": str(tmp_path / "empty")}}
    )
    assert facts["embedding"] == "hash"
    assert "未安装" in facts["embedding_detail"]
    assert embeddings.dim == 1024


def test_mode_off_skips_the_local_model_even_when_installed(tmp_path: Path) -> None:
    _side, _embeddings, facts = providers.build_providers(
        {
            "embedding": {"dim": 1024},
            "local_embedding": {"mode": "off", "dir": str(installed_dir(tmp_path))},
        }
    )
    assert facts["embedding"] == "hash"
    assert facts["embedding_detail"] == "本地模型已关闭"


def test_required_mode_refuses_to_start_on_hash_vectors(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError) as excinfo:
        providers.build_providers(
            {
                "embedding": {"dim": 1024},
                "local_embedding": {"mode": "required", "dir": str(tmp_path / "empty")},
            }
        )
    assert "local embedding required" in str(excinfo.value)


def test_unknown_model_id_is_reported(tmp_path: Path) -> None:
    with pytest.raises(local.LocalModelUnavailable) as excinfo:
        local.spec_for("no-such-model")
    assert "未知的本地模型" in str(excinfo.value)
