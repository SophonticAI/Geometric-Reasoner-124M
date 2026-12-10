#!/usr/bin/env python3
"""Canonical memory-safe entrypoint for the historical MiniBench evaluator.

The byte-frozen source is retained as ``eval_mini_frozen.py`` for provenance,
but it must not be executed directly because its autoregressive MLX loop keeps
completed Metal allocations cached.  The bounded implementation preserves its
generation semantics and clears completed cache allocations after each token.
"""

from eval_mini_cache_bounded import main


if __name__ == "__main__":
    main()
