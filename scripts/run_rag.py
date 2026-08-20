from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, RAGConfig
from src.embeddings import SentenceTransformerEmbeddings
from src.llm import OpenAILLM
from src.rag_pipeline import RAGPipeline
from src.retriever import Retriever


def main() -> None:
    config = RAGConfig()
    if not (config.index_dir / "index.faiss").exists():
        raise SystemExit("Index not found. Run: python scripts/build_index.py")
    pipeline = RAGPipeline(
        Retriever.load(config.index_dir, SentenceTransformerEmbeddings(config.embedding_model)),
        llm=OpenAILLM(config.llm_model),
        config=config,
    )
    question = input("Question (press Enter to quit): ").strip()
    if not question:
        return
    response = pipeline.ask(question)
    print("\nANSWER\n" + response.answer)
    print("\nRETRIEVED CONTEXT")
    for number, (source, text) in enumerate(zip(response.sources, response.context), 1):
        print(f"\n[{number}] {source}\n{text}")


if __name__ == "__main__":
    main()
