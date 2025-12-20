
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

    classic_bir_tab, extended_bir_tab, classic_bir_no_rel_tab, extended_bir_no_rel_tab = st.tabs([
        "Classic Binary Independence Model",
        "Extended Binary Independence Model",
        "Classic BIR - without relevance data",
        "Extended BIR - without relevance data",
    ])

    func(classic_bir_tab, "bir_binary_rel", doc_term, inverted_index, queries, relevance)
    func(extended_bir_tab, "bir_extended_rel", doc_term, inverted_index, queries, relevance)
    func(classic_bir_no_rel_tab, "bir_binary_no_rel", doc_term, inverted_index, queries, relevance)
    func(extended_bir_no_rel_tab, "bir_extended_no_rel", doc_term, inverted_index, queries, relevance)

def main_cached(st, mle_results: Result, laplace_results: Result, jelinek_results: Result, dirichlet_results: Result):
    classic_bir_tab, extended_bir_tab, classic_bir_no_rel_tab, extended_bir_no_rel_tab = st.tabs([
        "Classic Binary Independence Model",
        "Extended Binary Independence Model",
        "Classic BIR - without relevance data",
        "Extended BIR - without relevance data",
    ])

    func_cached(classic_bir_tab, mle_results)
    func_cached(extended_bir_tab, laplace_results)
    func_cached(classic_bir_no_rel_tab, jelinek_results)
    func_cached(extended_bir_no_rel_tab, dirichlet_results)