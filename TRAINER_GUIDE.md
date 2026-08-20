# Trainer Guide

## 00:00-00:10: LLM Testing Introduction

**Explain:** LLM output is variable, conversational, and judged by meaning. **Key concepts:** nondeterminism, test oracles, risk-based testing. **Demonstrate:** exact-match failure for “30 days” versus “thirty days.” **Ask:** What makes an answer acceptable? **Outcome:** Participants can name one limitation of exact string assertions.

## 00:10-00:25: LLM Testing Fundamentals

**Explain:** Separate tests for retrieval, generation, safety, and regression. **Key concepts:** positive and negative cases, evaluation datasets, quality gates. **Demonstrate:** inspect `evaluation_dataset.csv`. **Ask:** Which cases should block a release? **Outcome:** Participants identify test data as a product asset.

## 00:25-00:40: RAG Architecture

**Explain:** User question -> retrieval -> context -> prompt -> LLM -> answer. **Key concepts:** embeddings, chunks, top-K, grounding. **Demonstrate:** `run_rag.py` and its retrieved sources. **Ask:** Where can a correct answer be lost? **Outcome:** Participants can locate failure points.

## 00:40-00:50: RAG Testing Strategy

**Explain:** Context quality and answer quality need different checks. **Key concepts:** Context Precision, Context Recall, Faithfulness, Answer Relevancy. **Demonstrate:** compare a grounded answer with an unsupported answer. **Ask:** Which metric would reveal missing evidence? **Outcome:** Participants map metrics to risks.

## 00:50-01:05: Setup

**Explain:** Virtual environments and API-key hygiene. **Key concepts:** `.env`, local FAISS, external LLM. **Demonstrate:** build the index and run pytest. **Ask:** What should never enter source control? **Outcome:** Everyone can execute the baseline commands.

## 01:05-01:20: Baseline Evaluation

**Explain:** Ragas scores are signals, not absolute truth. **Demonstrate:** run `python scripts/run_evaluation.py`. **Ask:** Which examples influenced a score? **Outcome:** Participants record a baseline and inspect individual cases.

## 01:20-01:40: Bad Retrieval Exercise

**Explain:** Top-K is a quality and cost tradeoff. **Demonstrate:** top-K 5 versus 1. **Ask:** Why could precision rise while recall falls? **Outcome:** Participants connect configuration to metric movement.

## 01:40-01:55: Debugging Exercise

**Explain:** Debug by inspecting the question, retrieved chunks, prompt, and answer in order. **Demonstrate:** tiny chunks and unsupported questions. **Ask:** Is this retrieval, generation, or test-data failure? **Outcome:** Participants propose a targeted fix and regression case.

## 01:55-02:00: Wrap-up

**Explain:** Evaluation belongs in the delivery lifecycle. **Ask:** What would you quality-gate first? **Outcome:** Participants leave with a practical CI/CD design.

## CI/CD Quality Gate

A simple pipeline is: `git commit -> build index -> run RAG evaluation -> calculate metrics -> compare thresholds -> pass/fail quality gate`.

Pin dependencies, keep a small stable evaluation set in source control, store score artifacts, and fail the build when a critical metric falls below its agreed threshold. Review score changes alongside the examples that caused them; do not hide all evaluation behind one average.
