
import streamlit as st
from helpers.to_dataframe import metric_to_dataframe


def display_all_metrics(st, metrics):
    """
    Docstring for display_table_metrics
    
    :param matrics: a Metrics object containing all the evaluation metrics for a set of queries
    :return: None 
    """
    st.subheader("Precision per Query")
    st.dataframe(metric_to_dataframe(metrics.precisions))

    st.subheader("Reciprocal Rank per Query")
    st.dataframe(metric_to_dataframe(metrics.reciprocal_rank))

    st.subheader("DCG at k per Query")
    st.dataframe(metric_to_dataframe(metrics.dcg_at_k))