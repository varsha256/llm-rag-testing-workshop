"""Analytical RAG Evaluation Dashboard for the workshop.

This dashboard uses Ragas with OpenAI-backed LLM-as-a-judge metrics so
participants can inspect real evaluation results row by row.
"""

from __future__ import annotations

from typing import Final

import pandas as pd
import streamlit as st

from footer import render_footer
from header import render_header
from theme import render_dark_theme


MANDATORY_COLUMNS: Final[tuple[str, ...]] = (
    "question",
    "contexts",
    "answer",
    "ground_truth",
)
FAILURE_THRESHOLD: Final[float] = 0.5
METRIC_COLUMNS: Final[tuple[str, ...]] = (
    "Faithfulness",
    "Answer Relevance",
    "Context Precision",
)


def initialise_state() -> None:
    """Keep the latest upload and evaluation available across Streamlit reruns."""
    if "evaluation_data" not in st.session_state:
        st.session_state.evaluation_data = None
    if "evaluation_results" not in st.session_state:
        st.session_state.evaluation_results = None


def validate_dataset(dataset: pd.DataFrame) -> list[str]:
    """Return missing required columns in a stable, readable order."""
    return [column for column in MANDATORY_COLUMNS if column not in dataset.columns]


def run_ragas_evaluation(dataset: pd.DataFrame, api_key: str) -> pd.DataFrame:
    """Evaluate each uploaded row with Ragas and return auditable results."""
    if not api_key.strip():
        raise ValueError("Enter an OpenAI API key before running the evaluation.")

    from datasets import Dataset
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    records = []
    for row in dataset.fillna("").to_dict("records"):
        contexts = [
            context.strip()
            for context in str(row["contexts"]).split("\n\n")
            if context.strip()
        ]
        if not contexts:
            contexts = [str(row["contexts"])] if str(row["contexts"]).strip() else []
        records.append(
            {
                "user_input": str(row["question"]),
                "retrieved_contexts": contexts,
                "response": str(row["answer"]),
                "reference": str(row["ground_truth"]),
            }
        )

    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    )
    evaluation = evaluate(
        Dataset.from_list(records),
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
    )
    scored = evaluation.to_pandas()
    results = dataset.copy()
    results["Faithfulness"] = scored["faithfulness"].astype(float)
    results["Answer Relevance"] = scored["answer_relevancy"].astype(float)
    results["Context Precision"] = scored["context_precision"].astype(float)
    results["Status"] = results[list(METRIC_COLUMNS)].min(axis=1).apply(
        lambda score: "FAIL" if score < FAILURE_THRESHOLD else "PASS"
    )
    return results


def style_results(results: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Highlight failed rows and individual metric cells for quick auditing."""
    def highlight_row(row: pd.Series) -> list[str]:
        color = "background-color: #3A2028; color: #FFD7DE" if row["Status"] == "FAIL" else ""
        return [color] * len(row)

    def highlight_metric(value: float) -> str:
        return "background-color: #6B2938; color: #FFE8ED" if value < FAILURE_THRESHOLD else ""

    return (
        results.style
        .apply(highlight_row, axis=1)
        .map(highlight_metric, subset=list(METRIC_COLUMNS))
        .format({metric: "{:.3f}" for metric in METRIC_COLUMNS})
        .set_table_styles(
            [
                {
                    "selector": "table",
                    "props": [
                        ("background-color", "#151D33"),
                        ("color", "#F4F7FF"),
                        ("border-collapse", "collapse"),
                    ],
                },
                {
                    "selector": "th",
                    "props": [
                        ("background-color", "#1C2742"),
                        ("color", "#00FFA3"),
                        ("border-bottom", "1px solid #3A496B"),
                        ("padding", "10px"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("background-color", "#151D33"),
                        ("color", "#F4F7FF"),
                        ("border-bottom", "1px solid #283653"),
                        ("padding", "10px"),
                    ],
                },
                {
                    "selector": "tbody tr:hover td",
                    "props": [("background-color", "#243252")],
                },
            ]
        )
    )


def render_metric_card(title: str, value: float, description: str) -> None:
    """Show one aggregate metric and its plain-language workshop explanation."""
    st.metric(title, f"{value:.3f}", help=description)
    st.caption(description)


def main() -> None:
    st.set_page_config(
        page_title="RAG Evaluation Dashboard",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_dark_theme()
    render_header()
    initialise_state()

    st.title("RAG Evaluation Dashboard")
    st.write(
        "Upload a saved RAG test set, run an actual Ragas evaluation pass, and inspect "
        "which examples need attention."
    )

    with st.sidebar:
        with st.container(border=True):
            st.header("Evaluation Controls")
            secret_api_key = str(st.secrets.get("OPENAI_API_KEY", "")).strip()
            if secret_api_key:
                openai_api_key = secret_api_key
                st.success("OpenAI API key loaded from Streamlit secrets.")
            else:
                openai_api_key = st.text_input(
                    "OpenAI API Key",
                    type="password",
                    help="Used by Ragas for LLM-as-a-judge scoring and embeddings.",
                )
                st.caption("Alternatively, add OPENAI_API_KEY to `.streamlit/secrets.toml`.")
            st.divider()
            st.caption(f"Failing threshold: scores below {FAILURE_THRESHOLD:.1f}")
            st.caption("Ragas uses gpt-4o-mini and text-embedding-3-small for evaluation.")
        render_footer()

    uploaded_file = st.file_uploader("Upload CSV test dataset", type=["csv"])
    if uploaded_file is not None:
        try:
            dataset = pd.read_csv(uploaded_file)
        except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not read this CSV: {error}")
            st.stop()

        missing_columns = validate_dataset(dataset)
        if missing_columns:
            st.error(
                "This dataset is missing mandatory column(s): "
                + ", ".join(f"`{column}`" for column in missing_columns)
            )
            st.info(
                "Required columns are `question`, `contexts`, `answer`, and `ground_truth`."
            )
            st.session_state.evaluation_data = None
            st.session_state.evaluation_results = None
            st.stop()
        else:
            st.session_state.evaluation_data = dataset
            st.success(f"Validated {len(dataset)} test row(s). Ready to evaluate.")

    if st.session_state.evaluation_data is None:
        st.info("Upload a valid CSV to enable the evaluation pipeline.")
        st.stop()

    dataset = st.session_state.evaluation_data
    st.subheader("Evaluation Setup")
    st.caption(
        "Each row represents one question, its retrieved context, the generated answer, "
        "and an expected human reference answer."
    )
    st.dataframe(dataset.head(5), use_container_width=True, hide_index=True)

    if st.button("🚀 Run RAG Evaluation Pipeline", type="primary", use_container_width=True):
        with st.spinner("Evaluating test rows..."):
            try:
                st.session_state.evaluation_results = run_ragas_evaluation(dataset, openai_api_key)
            except Exception as error:
                st.session_state.evaluation_results = None
                st.error(f"Ragas evaluation failed: {error}")
        if st.session_state.evaluation_results is not None:
            st.success("Ragas evaluation complete. Review the aggregate scores and failed rows below.")

    results = st.session_state.evaluation_results
    if results is None:
        st.info("Click the evaluation button to generate metric results.")
        st.stop()

    st.subheader("Aggregate Quality Signals")
    metric_columns = st.columns(3)
    descriptions = {
        "Faithfulness": "Are the answer's claims supported by the retrieved context?",
        "Answer Relevance": "Does the generated answer directly address the user's question?",
        "Context Precision": "Are the most relevant retrieved chunks ranked ahead of noise?",
    }
    for column, metric in zip(metric_columns, METRIC_COLUMNS):
        with column:
            render_metric_card(metric, float(results[metric].mean()), descriptions[metric])

    failed_rows = int((results["Status"] == "FAIL").sum())
    if failed_rows:
        st.warning(
            f"{failed_rows} row(s) fall below the {FAILURE_THRESHOLD:.1f} threshold. "
            "Inspect the highlighted metrics before treating this run as healthy."
        )
    else:
        st.success("All evaluated rows meet the workshop threshold.")

    st.subheader("Row-Level Audit")
    st.caption(
        "Red rows contain at least one failing metric. Red metric cells show the specific signal that failed."
    )
    st.dataframe(style_results(results), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
