
import streamlit as st
from ui import data, vsm, lsi, bir, language_models
from helpers.load import load_all_results
from helpers.util import get_sub_all_results
from helpers.to_dataframe import queries_to_dataframe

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
    doc_term = load_doc_term_csv('data/doc_term.csv')
    inverted_index = load_inverted_index_csv('data/inverted_index.csv')
    relevance = load_relevance_csv('data/relevance.csv')
    queries = load_preprocessed_queries_csv('data/queries.csv')

    data_tab, vsm_tab, lsi_tab, bir_tab, language_models_tab = st.tabs([
        "Data Exploration",
        "Vector Space Model",
        "Latent Semantic Indexing",
        "Binary Independence Model",
        "Language Models",
    ])
    

    with data_tab:
        df = queries_to_dataframe(queries)
        selection = st.dataframe(
            df,
            on_select="rerun",
            selection_mode="multi-row",
            hide_index=True,
        )

        if not selection.selection.rows:
            selected_query_ids = df.iloc[:, 0].tolist()
        else:
            selected_query_ids = df.iloc[selection.selection.rows, 0].tolist()
        selected_all_results = get_sub_all_results(all_results, selected_query_ids)

        data.main(st, doc_term, inverted_index, queries, relevance)

    with vsm_tab:
        # vsm.main(st, doc_term, inverted_index, selected_queries, relevance)
        vsm.main_cached(st, selected_all_results['vsm'])

    with lsi_tab:
        # lsi.main(st, doc_term, inverted_index, selected_queries, relevance)
        lsi.main_cached(st, selected_all_results['lsi'])

    with language_models_tab:
        # language_models.main(st, doc_term, inverted_index, selected_queries, relevance)
        language_models.main_cached(
            st,
            selected_all_results['lm_mle'],
            selected_all_results['lm_laplace'],
            selected_all_results['lm_jelinek'],
            selected_all_results['lm_dirichlet'],
        )
        
    with bir_tab:
        # bir.main(st, doc_term, inverted_index, selected_queries, relevance)
        bir.main_cached(
            st,
            selected_all_results['bir_binary_rel'],
            selected_all_results['bir_extended_rel'],
            selected_all_results['bir_binary_no_rel'],
            selected_all_results['bir_extended_no_rel'],
        )