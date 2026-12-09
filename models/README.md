# Vendored embedding model

`models--BAAI--bge-small-zh-v1.5/` is the encoder behind the vector recall path.
It lives in the repository so retrieval works with no network, no API key and no
model server: `src/ams/embedding.py` resolves this directory directly and never
contacts the Hugging Face Hub.

## What is here

| | |
|---|---|
| upstream | [`BAAI/bge-small-zh-v1.5`](https://huggingface.co/BAAI/bge-small-zh-v1.5) |
| revision | `7999e1d3359715c523056ef9478215996d62a620` |
| dimensions | 512 |
| max tokens | 512 |
| language | Chinese (21128-token WordPiece vocabulary) |
| weights | `model.safetensors`, ~91 MB, tracked by Git LFS |
| licence | MIT, per the upstream model card |

The layout mirrors the Hugging Face cache (`snapshots/<revision>/`) so the tree can
be produced by `snapshot_download` and consumed by `from_pretrained` without a
translation step.

`pytorch_model.bin` was removed after download: it is a second copy of the same
weights, and `from_pretrained` prefers `safetensors` anyway.

## Why this model and not the English one

`BAAI/bge-small-en-v1.5` was evaluated first and rejected on measurement, not
preference. Its vocabulary is the 30k English WordPiece table, so a Chinese query
tokenised to `[UNK]` throughout:

```
插件计划 召回 预算 -> ['[CLS]', '[UNK]', '[UNK]', '[UNK]', '[UNK]', '[UNK]', '[UNK]', '[UNK]', '[UNK]', '[SEP]']
```

Every Chinese fact then encoded to the same all-`[UNK]` vector, so cosine similarity
was constant across the corpus. That is worse than having no vector path at all:
fusion still credits the path, so unrelated facts would enter the candidate set with
a similarity score. The corpus here is Chinese (`docs/*.md`, `bench/synth/data`), so
the Chinese checkpoint is the only correct choice.

Measured on the vendored model, query `记忆系统的事实抽取准确率`:

```
0.6773  事实抽取的准确率要达到75%
0.2146  今天天气不错
```

The gap is what makes `VECTOR_SIMILARITY_FLOOR` in `src/ams/retrieve.py` work.

## Reference behaviour

* **CLS pooling.** BGE is fitted with `[CLS]` as the sentence representation; mean
  pooling would place vectors in a different space than the one the model was
  trained in.
* **L2 normalisation before storing.** `index._similarity` converts vec0's L2
  distance to cosine via `1 - d²/2`, which is only cosine for unit vectors.
* **Query instruction prefix.** Queries prepend
  `为这个句子生成表示以用于检索相关文章：`; passages must not. `LocalEmbedder.__call__`
  embeds passages, `LocalEmbedder.embed_query` embeds queries.

## Refreshing

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5', allow_patterns=['*.json','*.txt','*.safetensors'], cache_dir='models')"
```

Then delete `pytorch_model.bin` if it was fetched, and keep exactly one snapshot
directory: `snapshot_path()` raises rather than choosing when two are present, since
picking one would silently index into a different vector space than the stored
vectors came from.

Changing the model invalidates every stored vector. `facts_vec` is built at the
dimension of the embedder in use, so a swap needs the vector table dropped and
refilled — `ams rebuild` with the new model present, or drop `facts_vec` and let the
indexer recreate it:

```powershell
ams rebuild --reason "embedding model changed"
```

Note `facts_vec` is created with `IF NOT EXISTS` at the embedder's dimension, so an
existing table from a differently sized model has to be dropped first — otherwise the
insert fails on a dimension mismatch rather than reindexing.

## Running without it

Deleting this directory is supported. `load_embedder()` returns `None`, the vector
path stops voting, `RetrievalResult.degraded` reports `('vector',)`, and recall falls
back to FTS5 (Chinese bigram) plus the entity, slot and time paths. Tests never load
the model, so CI does not need the LFS objects.