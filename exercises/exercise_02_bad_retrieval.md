# Exercise 2: Bad Retrieval

Run the evaluation with `python scripts/run_evaluation.py --top-k 1`.

Ask:
- What changed in the retrieved context?
- Which metrics moved?
- Why might Context Recall decrease when only one chunk is returned?
- Can Context Precision improve while the answer gets worse?

Restore `top_k=5` after the experiment.
