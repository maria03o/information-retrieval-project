import streamlit as st
from helpers.util import get_sub_relevance

from helpers.load import (
    load_relevance_csv,
    load_doc_term_csv,
    load_inverted_index_csv,
    load_preprocessed_queries_csv,
)
from helpers.to_dataframe import (
    doc_term_to_dataframe, 
    inverted_index_to_dataframe, 
    queries_to_dataframe,
    relevance_to_dataframe,
)

def main(st, doc_term, inverted_index, queries, relevance):

    st.subheader("Queries Selection")
    df = queries_to_dataframe(queries)
    selection = st.dataframe(df, on_select="rerun", selection_mode="multi-row", hide_index=True)

    if not selection.selection.rows:
        selected_query_ids = df.iloc[:, 0].tolist()
    else:
        selected_query_ids = df.iloc[selection.selection.rows, 0].tolist()

    st.subheader("Direct Index (Document-Term Matrix)")
    st.dataframe(doc_term_to_dataframe(doc_term))

    st.subheader("Inverted Index (Term-Document Matrix)")
    st.dataframe(inverted_index_to_dataframe(inverted_index))

    st.subheader("Relevance Judgments")
    st.dataframe(relevance_to_dataframe(get_sub_relevance(relevance, selected_query_ids)))

    return selected_query_ids

if __name__ == "__main__":
    
    doc_term = load_doc_term_csv('data/doc_term.csv')
    inverted_index = load_inverted_index_csv('data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('data/queries.csv')
    relevance = load_relevance_csv('data/relevance.csv')

    st.set_page_config(
        page_title="RI Project",
        page_icon=":bar_chart:",
        layout="wide"
    )

    main(st, doc_term, inverted_index, queries, relevance)
    