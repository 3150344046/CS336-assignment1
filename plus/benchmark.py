"""Measure BPE encoding time on the same UTF-8 corpus for either implementation."""

import argparse
from time import perf_counter

from lab_tools.prepare import documents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=["original", "plus"])
    parser.add_argument("model")
    parser.add_argument("corpus")
    args = parser.parse_args()

    if args.variant == "original":
        from tokenizer_lab_code.storage import load_model
    else:
        from .tokenizer_lab_code_plus.storage import load_model

    tokenizer = load_model(args.model)
    encode_seconds = 0.0
    token_count = 0
    for story in documents(args.corpus):
        start = perf_counter()
        ids = tokenizer.encode(story)
        encode_seconds += perf_counter() - start
        token_count += len(ids)

    print(f"encode_seconds={encode_seconds:.3f}")
    print(f"tokens={token_count:,}")
    if encode_seconds:
        print(f"tokens_per_second={token_count / encode_seconds:,.0f}")


if __name__ == "__main__":
    main()
