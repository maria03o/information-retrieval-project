
import streamlit as st
from ui import data, metrics, util
from helpers.load import load_all_results, load_inverted_all_results
from helpers.util import get_sub_all_results, get_sub_inverted_all_results

from helpers.load import ( 
    load_relevance_csv, 
    load_doc_term_csv, 
    load_inverted_index_csv, 
    load_preprocessed_queries_csv,
)


def main():
    pass 

if __name__ == "__main__":

    st.title("Retrieval Models Project")
    st.set_page_config(
        page_title="RI Project",
        page_icon=":bar_chart:",
        layout="wide"
    )


    # Load all cached results
    all_results = load_all_results()
    inverted_all_results = load_inverted_all_results()
    doc_term = load_doc_term_csv('data/doc_term.csv')
    inverted_index = load_inverted_index_csv('data/inverted_index.csv')
    relevance = load_relevance_csv('data/relevance.csv')
    queries = load_preprocessed_queries_csv('data/queries.csv')

    data_tab, vsm_tab, lsi_tab, bir_tab, language_models_tab, metrics_comparison_tab = st.tabs([
        "Data Exploration",
        "Vector Space Model",
        "Latent Semantic Indexing",
        "Binary Independence Model",
        "Language Models",
        "Mertrics Comparison",
    ])

    with data_tab:
        selected_query_ids = data.main(st, doc_term, inverted_index, queries, relevance)

        selected_all_results = get_sub_all_results(all_results, selected_query_ids)
        selected_inverted_all_results = get_sub_inverted_all_results(inverted_all_results, selected_query_ids)

    def display_model_ui(st, results, model_name):
        util.display_model_ui(st, results, relevance, model_name)

    with vsm_tab:
        display_model_ui(st, selected_all_results['vsm'], 'vsm')

    with lsi_tab:
        display_model_ui(st, selected_all_results['lsi'], 'lsi')

    with language_models_tab:
        mle_tab, laplace_tab, jelinek_tab, dirichlet_tab = st.tabs([
            "Maximum Likelihood Estimation",
            "Laplace Smoothing",
            "Jelinek-Mercer Smoothing",
            "Dirichlet Smoothing",
        ])

        with mle_tab:
            display_model_ui(st, selected_all_results['lm_mle'], 'lm_mle')
        with laplace_tab:
            display_model_ui(st, selected_all_results['lm_laplace'], 'lm_laplace')
        with jelinek_tab:
            display_model_ui(st, selected_all_results['lm_jelinek'], 'lm_jelinek')
        with dirichlet_tab:
            display_model_ui(st, selected_all_results['lm_dirichlet'], 'lm_dirichlet')

    with bir_tab:
        classic_bir_tab, extended_bir_tab, classic_bir_no_rel_tab, extended_bir_no_rel_tab, bm25_tab = st.tabs([
            "Classic Binary Independence Model",
            "Extended Binary Independence Model",
            "Classic BIR - without relevance data",
            "Extended BIR - without relevance data",
            "BM25",
        ])

        with classic_bir_tab:
            display_model_ui(st, selected_all_results['bir_binary_rel'], 'bir_binary_rel')
        with extended_bir_tab:
            display_model_ui(st, selected_all_results['bir_extended_rel'], 'bir_extended_rel')
        with classic_bir_no_rel_tab:
            display_model_ui(st, selected_all_results['bir_binary_no_rel'], 'bir_binary_no_rel')
        with extended_bir_no_rel_tab:
            display_model_ui(st, selected_all_results['bir_extended_no_rel'], 'bir_extended_no_rel')
        with bm25_tab:
            display_model_ui(st, selected_all_results['bm25'], 'bm25')

    with metrics_comparison_tab:
        metrics.main(st, selected_inverted_all_results)
    