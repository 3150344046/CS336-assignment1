"""教师提供：明确使用十六进制保存 bytes；缓存和词表不能互相混用。"""

import hashlib
import json
from collections import Counter
from pathlib import Path

from .common import TrainingResult, validate_special_tokens
from .pretokenize import PATTERN
from .tokenizer import Tokenizer


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def save_cache(path, counts: Counter[bytes], *, special_tokens, pattern=PATTERN, source=None) -> None:
    write_json(
        path,
        {
            "format": "cs336-pretoken-counts-v1",
            "special_tokens": validate_special_tokens(special_tokens),
            "pattern": pattern,
            "source": str(source) if source is not None else None,
            "source_sha256": file_sha256(source) if source is not None else None,
            "counts": [[raw.hex(), count] for raw, count in sorted(counts.items())],
        },
    )


def load_cache(path) -> tuple[Counter[bytes], dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != "cs336-pretoken-counts-v1":
        raise ValueError("不是本实验的 pre-token 缓存")
    validate_special_tokens(data["special_tokens"])
    if not isinstance(data["pattern"], str) or not data["pattern"]:
        raise ValueError("缓存缺少有效 pattern")
    counts = Counter()
    for raw, count in data["counts"]:
        token = bytes.fromhex(raw)
        if not token or token in counts or type(count) is not int or count <= 0:
            raise ValueError("缓存 token 必须非空、唯一，次数必须为正整数")
        counts[token] = count
    return counts, data


def _merge_data(tokenizer: Tokenizer, *, combined: bool) -> dict:
    # 显式传入旧式 bytes 规则时保留原文件格式。
    if tokenizer.merges and isinstance(tokenizer.merges[0][0], bytes):
        return {
            "format": "cs336-bpe-model-v1" if combined else "cs336-merges-hex-v1",
            "merges": [[a.hex(), b.hex()] for a, b in tokenizer.merges],
        }
    # 两个数组按 rank 对齐，避免 JSON 对象只能使用字符串键的限制。
    return {
        "format": "cs336-bpe-model-v2" if combined else "cs336-merges-id-v2",
        "merges": tokenizer.merges,
        "merge_ids": [tokenizer.merge_dict[pair] for pair in tokenizer.merges],
    }


def _read_merges(data):
    if data["format"] in ("cs336-bpe-model-v1", "cs336-merges-hex-v1"):
        return [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in data["merges"]], None
    pairs = [(a, b) for a, b in data["merges"]]
    if any(type(a) is not int or type(b) is not int for a, b in pairs):
        raise ValueError("合并表需要整数 ID 对")
    return pairs, dict(zip(pairs, data["merge_ids"], strict=True))


def _read_vocab(data):
    vocab = {}
    for token_id, hex_bytes in data["vocab"]:
        if type(token_id) is not int or token_id in vocab:
            raise ValueError("词表 ID 必须是唯一整数")
        vocab[token_id] = bytes.fromhex(hex_bytes)
    return vocab


def save_model(path, result: TrainingResult, *, special_tokens, pattern=PATTERN, metadata=None) -> None:
    checked = Tokenizer(
        result.vocab, result.merges, special_tokens, pattern=pattern, merge_dict=result.merge_dict or None
    )
    rules = _merge_data(checked, combined=True)
    write_json(
        path,
        {
            **rules,
            "special_tokens": special_tokens,
            "pattern": pattern,
            "vocab": [[i, raw.hex()] for i, raw in sorted(checked.vocab.items())],
            "trace": [
                {"step": s.step, "pair": rules["merges"][s.step], "frequency": s.frequency} for s in result.trace
            ],
            "metadata": metadata or {},
        },
    )


def load_model(path) -> Tokenizer:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") not in ("cs336-bpe-model-v1", "cs336-bpe-model-v2"):
        raise ValueError("不是本实验的 BPE 词表文件")
    merges, merge_dict = _read_merges(data)
    return Tokenizer(_read_vocab(data), merges, data["special_tokens"], pattern=data["pattern"], merge_dict=merge_dict)


def save_vocab_merges(vocab_filepath, merges_filepath, vocab, merges, *, merge_dict=None):
    """双文件分别保存十六进制词表和按优先级排列的 ID 规则。"""
    if Path(vocab_filepath).resolve() == Path(merges_filepath).resolve():
        raise ValueError("vocab 和 merges 必须保存到两个不同文件")
    checked = Tokenizer(vocab, merges, merge_dict=merge_dict)
    write_json(vocab_filepath, {
        "format": "cs336-vocab-hex-v1",
        "vocab": [[i, raw.hex()] for i, raw in sorted(checked.vocab.items())],
    })
    write_json(merges_filepath, _merge_data(checked, combined=False))


def read_tokenizer_files(vocab_filepath, merges_filepath):
    vocab_data = json.loads(Path(vocab_filepath).read_text(encoding="utf-8"))
    merges_data = json.loads(Path(merges_filepath).read_text(encoding="utf-8"))
    if not isinstance(vocab_data, dict) or vocab_data.get("format") != "cs336-vocab-hex-v1":
        raise ValueError("词表文件格式错误；应由 save_vocab_merges 保存")
    if not isinstance(merges_data, dict) or merges_data.get("format") not in ("cs336-merges-hex-v1", "cs336-merges-id-v2"):
        raise ValueError("合并表文件格式错误；不能传入旧的 tokenizer.json 或缓存")
    merges, merge_dict = _read_merges(merges_data)
    return _read_vocab(vocab_data), merges, merge_dict


def load_vocab_merges(vocab_filepath, merges_filepath):
    checked = Tokenizer.from_files(vocab_filepath, merges_filepath)
    return checked.vocab, checked.merges
