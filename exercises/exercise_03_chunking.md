# Exercise 3: Chunking

Try `python scripts/build_index.py --chunk-size 50 --chunk-overlap 0`, then `python scripts/run_evaluation.py --chunk-size 50 --chunk-overlap 0`. Compare it with the baseline (`500`, `50`).

Inspect a multi-step question and its chunks. Discuss why very small chunks can separate a rule from its exception, while very large chunks can dilute retrieval precision.
