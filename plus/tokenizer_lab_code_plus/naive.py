"""A 版：每轮重新统计所有预分词片段中的 ID 对。"""

from collections import Counter
from itertools import pairwise

from .common import BytePair, MergeStep, Pair, Sequence, TrainingResult, Word, check_record, initialize, prefer_pair


def count_pairs(words: list[Word]) -> Counter[Pair]:
    """每个相邻位置贡献该片段的语料频次，重叠位置也计数。"""
    counts = Counter()
    for word in words:
        for pair in pairwise(word.tokens):
            counts[pair] += word.frequency
    return counts


def select_pair(pair_counts: Counter[Pair]) -> Pair | None:
    """先取最大正频次，平局按左 ID、右 ID 依次取小。"""
    best = None
    best_count = 0
    for pair, count in pair_counts.items():
        if count > best_count or (count == best_count and best is not None and prefer_pair(pair, best)):
            best = pair
            best_count = count
    return best


def merge_sequence(
    sequence: Sequence | tuple[bytes, ...], pair: Pair | BytePair, merged_id: int | None = None
) -> Sequence | tuple[bytes, ...]:
    """从左至右替换互不重叠的匹配位置，未命中时复用原序列。"""
    left, right = pair
    if merged_id is None:
        if not isinstance(left, bytes) or not isinstance(right, bytes):
            raise ValueError("合并 ID 对需要提供结果 ID")
        merged_id = left + right
    result = []
    start = 0
    for i in range(len(sequence) - 1):
        if i >= start and sequence[i] == left and sequence[i + 1] == right:
            result.extend(sequence[start:i])
            result.append(merged_id)
            start = i + 2
    if not start:
        return sequence
    result.extend(sequence[start:])
    return tuple(result)


def record_merge(result: TrainingResult, pair: Pair | BytePair) -> int:
    """每轮只构造一次新词条，所有匹配位置共用其 ID。"""
    left, right = pair
    if isinstance(left, bytes) and isinstance(right, bytes):
        merged_id = result.register_token(left + right)
        result.merges.append(pair)
        return merged_id
    raw = result.vocab[left] + result.vocab[right]
    merged_id = result.special_ids.get(raw, len(result.vocab))
    result.vocab[merged_id] = raw
    result.merges.append(pair)
    result.merge_dict[pair] = merged_id
    return merged_id


def train(
    counts: Counter[bytes],
    vocab_size: int,
    special_tokens: list[str] | None = None,
    *,
    trace: bool = False,
) -> TrainingResult:
    """教师提供：停止条件、训练调度与观察记录。"""
    words, result = initialize(counts, vocab_size, special_tokens)
    while len(result.vocab) < vocab_size:
        pair_counts = count_pairs(words)
        pair = select_pair(pair_counts)
        if pair is None:
            break
        previous = len(result.merges)
        merged_id = record_merge(result, pair)
        old_length = sum(len(word.tokens) for word in words)
        for word in words:
            word.tokens = merge_sequence(word.tokens, pair, merged_id)
        if sum(len(word.tokens) for word in words) >= old_length:
            raise AssertionError("A2/A3 没有产生有效合并，请检查候选和序列更新")
        check_record(result, pair, previous)
        if trace:
            result.trace.append(MergeStep(previous, pair, pair_counts[pair]))
    return result
