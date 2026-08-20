from pathlib import Path
import sys
import argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RAGConfig
from evaluation.ragas_evaluation import run_evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the workshop Ragas evaluation")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    args = parser.parse_args()
    run_evaluation(RAGConfig(top_k=args.top_k, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap))
