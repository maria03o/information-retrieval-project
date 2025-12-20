
import streamlit as st
from helpers.to_dataframe import metric_to_dataframe, inverted_metric_to_dataframe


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

def main_cached(st, inverted_all_results):
    """
        The display is as follows:
        - Each metric has a tab
        - Each tab displays a table for each query
        - Each table has the metric values for all the models
    """

    tab_names = ["Precision", "Reciprocal Rank", "DCG at k"]
    tabs = st.tabs(tab_names)

    metric_names = ["precision", "reciprocal_rank", "dcg_at_k"]

    for tab, tab_name, metric_name in zip(tabs, tab_names, metric_names):
        with tab:
            st.subheader(f"{tab_name} Comparison")
            metric_dict = inverted_all_results[metric_name]
            for query_id, model_metrics in metric_dict.items():
                st.write(f"#### Query: {query_id}")
                df = inverted_metric_to_dataframe({query_id: model_metrics})
                st.dataframe(df)