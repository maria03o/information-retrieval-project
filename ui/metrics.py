
import streamlit as st
from helpers.to_dataframe import metric_to_dataframe, inverted_metric_to_dataframe
from evaluation import metric_key_to_name, metric_name_to_key
from retrieval_models import model_key_to_name

def display_all_metrics(st, metrics):
    """
    Docstring for display_table_metrics
    
    :param matrics: a Metrics object containing all the evaluation metrics for a set of queries
    :return: None 
    """
    for metric_key, metric_value in metrics.items():
        metric_name = metric_key_to_name[metric_key]
        aggregated_value = sum(metric_value.values()) / len(metric_value)
        st.write(f"#### {metric_name} (Average over all queries): {aggregated_value:.5f}")
        df = metric_to_dataframe(metric_value)
        st.dataframe(df)

def main_cached(st, inverted_all_results):
    """
        The display is as follows:
        - Each metric has a tab
        - Each tab displays a table for each query
        - Each table has the metric values for all the models
    """

    tab_names = metric_name_to_key.keys()
    tabs = st.tabs(tab_names)

    for tab, tab_name in zip(tabs, tab_names):
        with tab:
            metric_dict = inverted_all_results[metric_name_to_key[tab_name]]
            
            aggregated_metrics = {
                model_name: sum(model_metrics[model_name] for model_metrics in metric_dict.values()) / len(metric_dict)
                for model_name in model_key_to_name.keys()
            }        
            st.write(f"#### Aggregated {tab_name} (Average over all queries)")
            agg_df = inverted_metric_to_dataframe(aggregated_metrics)
            st.dataframe(agg_df)

            for query_id, model_metrics in metric_dict.items():
                st.write(f"#### Query: {query_id}")
                df = inverted_metric_to_dataframe(model_metrics)
                st.dataframe(df)