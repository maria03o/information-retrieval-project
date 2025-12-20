
import streamlit as st
from evaluation.utils import all_metrics
from helpers.save import Result
from retrieval_models.utils import run_model
from helpers.to_dataframe import ranking_to_dataframe
from helpers.util import get_sub_metrics, get_sub_rankings
from ui.metrics import display_all_metrics

def main(st, doc_term, inverted_index, queries, relevance):

    rankings = run_model(
        model_name="vsm",
        inverted_index=inverted_index,
        doc_term=doc_term,
        queries=queries
    )

    st.subheader("Rankings")
    st.dataframe(ranking_to_dataframe(rankings))

    metrics = all_metrics(rankings, relevance)
    display_all_metrics(st, metrics)


def main_cached(st, results: Result):
    st.subheader("Rankings")
    st.dataframe(ranking_to_dataframe(results.rankings))

    display_all_metrics(st, results.metrics)
    