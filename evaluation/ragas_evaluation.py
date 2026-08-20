from __future__ import annotations

from datetime import datetime
from pathlib import Path
import json

import pandas as pd
from datasets import Dataset

from src.config import PROJECT_ROOT, RAGConfig
from src.embeddings import SentenceTransformerEmbeddings
from src.llm import OpenAILLM
from src.rag_pipeline import RAGPipeline
from src.retriever import Retriever


def run_evaluation(config: RAGConfig | None = None) -> dict:
    """Run Ragas 0.2.x metrics and save both JSON and CSV summaries."""
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

    config = config or RAGConfig()
    dataset_path = PROJECT_ROOT / "data" / "evaluation_dataset.csv"
    frame = pd.read_csv(dataset_path).fillna("")
    pipeline = RAGPipeline(
        Retriever.load(config.index_dir, SentenceTransformerEmbeddings(config.embedding_model)),
        llm=OpenAILLM(config.llm_model),
        config=config,
    )
    rows = []
    for item in frame.to_dict("records"):
        response = pipeline.ask(item["question"])
        rows.append(
            {
                "user_input": item["question"],
                "response": response.answer,
                "retrieved_contexts": response.context,
                "reference": item["ground_truth"],
                "reference_contexts": [item["expected_context"]] if item["expected_context"] else [],
            }
        )
    result = evaluate(
        Dataset.from_list(rows),
        metrics=[answer_relevancy, context_precision, context_recall, faithfulness],
    )
    scores = {name: float(value) for name, value in result.to_pandas().mean(numeric_only=True).items()}
    output_dir = PROJECT_ROOT / "evaluation" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    (output_dir / f"evaluation_{stamp}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    pd.DataFrame([scores]).to_csv(output_dir / f"evaluation_{stamp}.csv", index=False)
    print("==============================\nRAG EVALUATION RESULTS\n==============================")
    for name, value in scores.items():
        print(f"{name.replace('_', ' ').title():<22} {value:.2f}")
    return scores
