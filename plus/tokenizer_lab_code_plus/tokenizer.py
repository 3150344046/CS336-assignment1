"""基于 ID 对的 BPE 编码器。"""

from collections.abc import Iterable, Iterator
from itertools import pairwise

import regex

from .common import BytePair, Pair, validate_special_tokens
from .naive import merge_sequence
from .pretokenize import PATTERN, split_special


class Tokenizer:
    """训练结果可直接传入 merge_dict。旧版 bytes 规则在加载时转换。"""

    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[Pair] | list[BytePair],
        special_tokens: list[str] | None = None,
        *,
        merge_dict: dict[Pair, int] | None = None,
        pattern: str = PATTERN,
    ):
        self.vocab = dict(vocab)
        self.special_tokens = validate_special_tokens(special_tokens)
        if any(type(i) is not int or i < 0 or not isinstance(v, bytes) or not v for i, v in self.vocab.items()):
            raise ValueError("vocab 必须是非负整数到非空 bytes 的映射")
        if len(set(self.vocab.values())) != len(self.vocab):
            raise ValueError("词表中有重复的 bytes")

        # 本项目的单字节 ID 就是字节值。外部词表可能采用不同的编号。
        byte_ids = [None] * 256
        special_bytes = {token.encode("utf-8"): token for token in self.special_tokens}
        self.special_ids = {}
        for token_id, raw in self.vocab.items():
            if len(raw) == 1:
                byte_ids[raw[0]] = token_id
            if raw in special_bytes:
                self.special_ids[special_bytes[raw]] = token_id
        if None in byte_ids:
            raise ValueError("词表必须覆盖全部 256 个单字节")
        self._byte_ids = None if byte_ids == list(range(256)) else byte_ids
        for raw, token in special_bytes.items():
            if token not in self.special_ids:
                token_id = max(self.vocab) + 1
                self.vocab[token_id] = raw
                self.special_ids[token] = token_id

        self.merges = list(merges)
        self.merge_dict = self._resolve_merges(merge_dict)
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merge_dict)}
        self.pretoken_cache: dict[bytes, tuple[int, ...]] = {}
        self.pattern = regex.compile(pattern)

    def _resolve_merges(self, merge_dict: dict[Pair, int] | None) -> dict[Pair, int]:
        """按训练顺序构建 ID 规则。仅旧 bytes 文件需要临时反查组成项。"""
        if any(len(pair) != 2 for pair in self.merges):
            raise ValueError("每条合并规则需要两个 token")
        if self.merges and isinstance(self.merges[0][0], bytes):
            # 旧文件只提供 bytes 对，转换完成后释放临时索引。
            lookup = {raw: i for i, raw in self.vocab.items()}
            try:
                pairs = [(lookup[a], lookup[b]) for a, b in self.merges]
                if merge_dict is None:
                    merge_dict = {pair: lookup[a + b] for pair, (a, b) in zip(pairs, self.merges)}
            except KeyError as exc:
                raise ValueError("merge 的组成项或结果不在词表中") from exc
        else:
            pairs = self.merges

        if merge_dict is not None and len(merge_dict) != len(pairs):
            raise ValueError("merge_dict 和 merges 的规则数量不一致")

        resolved = {}
        missing = {}
        for left, right in pairs:
            if type(left) is not int or type(right) is not int or left not in self.vocab or right not in self.vocab:
                raise ValueError("merge 的组成项不在词表中")
            pair = (left, right)
            if pair in resolved:
                raise ValueError("merges 中有重复 pair")
            raw = self.vocab[left] + self.vocab[right]
            if merge_dict is None:
                # 仅传 vocab、merges 时按输出字节匹配，保留原规则顺序。
                missing.setdefault(raw, []).append(pair)
                resolved[pair] = None
            else:
                merged_id = merge_dict.get(pair)
                if type(merged_id) is not int or self.vocab.get(merged_id) != raw:
                    raise ValueError("merge 结果 ID 与词表不匹配")
                resolved[pair] = merged_id
        if missing:
            for token_id, raw in self.vocab.items():
                for pair in missing.pop(raw, ()):
                    resolved[pair] = token_id
            if missing:
                raise ValueError("merge 的结果不在词表中")
        return resolved

    @classmethod
    def from_files(cls, vocab_filepath: str, merges_filepath: str, special_tokens: list[str] | None = None):
        from .storage import read_tokenizer_files

        vocab, merges, merge_dict = read_tokenizer_files(vocab_filepath, merges_filepath)
        return cls(vocab, merges, special_tokens, merge_dict=merge_dict)

    def _encode_ids(self, raw: bytes) -> tuple[int, ...]:
        cached = self.pretoken_cache.get(raw)
        if cached is not None:
            return cached

        tokens = tuple(raw) if self._byte_ids is None else tuple(self._byte_ids[b] for b in raw)
        while len(tokens) > 1:
            best_rank = len(self.merges)
            best_pair = None
            for pair in pairwise(tokens):
                rank = self.merge_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_pair = pair
                    best_rank = rank
            if best_pair is None:
                break
            tokens = merge_sequence(tokens, best_pair, self.merge_dict[best_pair])
        self.pretoken_cache[raw] = tokens
        return tokens

    def encode_pretoken(self, raw: bytes) -> list[int]:
        """给调用方独立的列表，避免修改缓存中的结果。"""
        return list(self._encode_ids(raw))

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("encode 需要 str")
        ids = []
        for is_special, piece in split_special(text, self.special_tokens):
            if is_special:
                ids.append(self.special_ids[piece])
            else:
                for match in self.pattern.finditer(piece):
                    ids.extend(self._encode_ids(match.group().encode("utf-8")))
        return ids

    def decode(self, ids: list[int]) -> str:
        """TODO C2：查词表，拼接全部 bytes 后统一解码 UTF-8（errors='replace'）。

        不能逐个 token 解码，因为一个汉字/emoji 的字节可能分布在多个 token 中。
        空输入返回空字符串；未知 ID 抛出 KeyError，不要静默丢弃。
        """
        mybytes=b""
        for i in ids:
            mybytes=mybytes+self.vocab[i]
        return mybytes.decode("utf-8",errors='replace')

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """教师提供：逐项编码、逐项产出，不一次性读入全部输入。

        每个字符串视为完整的编码单元。不是支持任意字符切块的流式 BPE；
        encode_iterable(['hel', 'lo']) 不保证与 encode('hello') 的 IDs 相同。
        """
        for text in iterable:
            yield from self.encode(text)
