
import streamlit as st
from evaluation.utils import all_metrics
from retrieval_models.utils import run_model
from helpers.to_dataframe import ranking_to_dataframe
from ui.metrics import display_all_metrics
from helpers.save import Result

def func(tab, model, doc_term, inverted_index, queries, relevance):
    with tab:
        rankings = run_model(
            model_name=model,
            inverted_index=inverted_index,
            doc_term=doc_term,
            queries=queries
        )

        st.subheader("Rankings")
        st.dataframe(ranking_to_dataframe(rankings))

        metrics = all_metrics(rankings, relevance)
        display_all_metrics(st, metrics)
    
def func_cached(tab, results: Result):
    with tab:
        st.subheader("Rankings")
        st.dataframe(ranking_to_dataframe(results.rankings))

        display_all_metrics(st, results.metrics)

def main(st, doc_term, inverted_index, queries, relevance):

    mle_tab, laplace_tab, jelinek_mercer_tab, dirichlet_tab = st.tabs([
        "MLE",
        "Laplace Smoothing",
        "Jelinek-Mercer Smoothing",
        "Dirichlet Smoothing",
    ])

    func(mle_tab, "lm_mle", doc_term, inverted_index, queries, relevance)
    func(laplace_tab, "lm_laplace", doc_term, inverted_index, queries, relevance)
    func(jelinek_mercer_tab, "lm_jelinek", doc_term, inverted_index, queries, relevance)
    func(dirichlet_tab, "lm_dirichlet", doc_term, inverted_index, queries, relevance)

def main_cached(st, mle_results: Result, laplace_results: Result, jelinek_results: Result, dirichlet_results: Result):
    mle_tab, laplace_tab, jelinek_mercer_tab, dirichlet_tab = st.tabs([
        "MLE",
        "Laplace Smoothing",
        "Jelinek-Mercer Smoothing",
        "Dirichlet Smoothing",
    ])

    func_cached(mle_tab, mle_results)
    print(mle_results.rankings)
    func_cached(laplace_tab, laplace_results)
    func_cached(jelinek_mercer_tab, jelinek_results)
    func_cached(dirichlet_tab, dirichlet_results)