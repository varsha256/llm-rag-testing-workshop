# Exercise 1: Baseline Evaluation

1. Create `.env` from `.env.example` and add `OPENAI_API_KEY`.
2. Build the local index: `python scripts/build_index.py`.
3. Ask a question: `python scripts/run_rag.py`.
4. Inspect the answer, sources, and retrieved context.
5. Run `python scripts/run_evaluation.py` and record the four scores.

Discuss whether a good answer can still come from poor context. Treat the retrieved chunks as test evidence, not just implementation detail.
