# LLM Testing & RAG-Based Testing with Ragas

A beginner-friendly, two-hour hands-on workshop for QA Engineers, SDETs, and test engineers. It uses a small customer-support knowledge base, local FAISS retrieval, Sentence Transformers embeddings, and an OpenAI-compatible API for generation and Ragas evaluation.

## What You Will Learn

- Why exact-match assertions are insufficient for LLM output
- How retrieval-augmented generation (RAG) works and where it fails
- How to build evaluation data with positive, multi-step, and unsupported questions
- How to test retrieval, generation, grounding, and regression risk
- How to interpret Answer Relevancy, Context Precision, Context Recall, and Faithfulness
- How to turn evaluation scores into a CI/CD quality gate

## Architecture

```text
Question -> Embed question -> FAISS top-K retrieval -> Context
                                             |
                                             v
                                  Prompt + context -> LLM -> Answer
                                             |
                                             v
                         Ragas evaluation dataset -> metrics
```

## Prerequisites

- Python 3.10 or newer
- Internet access for the first Sentence Transformers model download
- An OpenAI API key for generation and Ragas metrics
- No Docker, local LLM, Milvus, or external vector database is required

## Setup

```bash
cd llm-rag-testing-workshop
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. Never commit `.env`.

## Run The Workshop

Build the baseline index (`chunk_size=500`, `chunk_overlap=50`, `top_k=5`):

```bash
python scripts/build_index.py
python scripts/run_rag.py
```

Run the offline unit tests:

```bash
pytest
```

Run the complete API-backed Ragas evaluation:

```bash
python scripts/run_evaluation.py
```

Results are written as timestamped JSON and CSV files in `evaluation/results/`.

## Metrics

- **Answer Relevancy:** whether the response addresses the question.
- **Context Precision:** whether the useful retrieved chunks are ranked highly.
- **Context Recall:** whether the context contains the information needed for the reference answer.
- **Faithfulness:** whether claims in the response are supported by retrieved context.

Scores vary with model, API behavior, embeddings, and data. Do not expect the same values on every run. Inspect individual examples as well as averages.

## Deliberately Bad Scenarios

1. **Bad retrieval:** use `top_k=1`; context recall may fall because fewer supporting chunks are available.
2. **Bad chunking:** use `chunk_size=50`, `chunk_overlap=0`; rules and exceptions may be separated.
3. **Unsupported questions:** use the negative examples in the CSV and check whether the system abstains instead of inventing a policy.

See [exercise_01_baseline.md](exercises/exercise_01_baseline.md), [exercise_02_bad_retrieval.md](exercises/exercise_02_bad_retrieval.md), [exercise_03_chunking.md](exercises/exercise_03_chunking.md), and [exercise_04_hallucination.md](exercises/exercise_04_hallucination.md).

## Traditional Tests Versus Semantic Tests

This assertion is brittle:

```python
assert actual == "The refund period is 30 days."
```

`Customers can request a refund within thirty days` is semantically correct but textually different. Combine deterministic checks, retrieval assertions, structured safety checks, and model-based evaluation rather than replacing all tests with one metric.

## Troubleshooting

- **Index not found:** run `python scripts/build_index.py` first.
- **Missing API key:** copy `.env.example` to `.env` and set `OPENAI_API_KEY`.
- **Slow first run:** Sentence Transformers downloads `all-MiniLM-L6-v2` once.
- **Ragas API errors:** keep the pinned `ragas==0.2.15` and reinstall with `pip install -r requirements.txt`.
- **API cost:** use the 18-row dataset, `gpt-4o-mini`, and a short workshop key; Ragas makes additional model calls.

## Suggested 2-Hour Flow

Follow [TRAINER_GUIDE.md](TRAINER_GUIDE.md): introduction, fundamentals, RAG architecture, setup, baseline, deliberately bad retrieval, debugging, and CI/CD wrap-up.

## CI/CD

`git commit -> build -> run evaluation -> compare metrics against thresholds -> pass/fail quality gate`. Store the evaluation artifact, review changed examples, and keep separate thresholds for grounding and relevance. See the trainer guide for the discussion.
