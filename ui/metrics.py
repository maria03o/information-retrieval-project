from helpers.to_dataframe import inverted_metric_to_dataframe, combined_inverted_metric_to_dataframe
from evaluation import metric_name_to_key, metric_key_to_name, gain
from retrieval_models import model_key_to_name, model_name_to_key
import pandas as pd

dataframe_height = 425

def display_compact_metric(st, metric_dict):
    """
    Display combined metric across all queries.

    :param st: Streamlit object
    :param metric_dict: (dict) {query_id: {model_name: metric_value}}
    :return: a DataFrame with model names as rows and query IDs as columns
    """
    columns = {"Model Name": list(model_name_to_key.keys())}
    for query_id, metrics in metric_dict.items():
        columns[f"Q{query_id}"] = [metrics[model_name] for model_name in model_key_to_name.keys()]
    combined_df = pd.DataFrame(columns)
    st.dataframe(combined_df)



def main(st, inverted_all_results):
    """
        The display is as follows:
        - Each metric has a tab
        - Each tab displays a table for each query
        - Each table has the metric values for all the models
    """

    tab_names = list(metric_name_to_key.keys()) + ["Gain"]
    *tabs, gain_tab = st.tabs(tab_names)

    for tab, tab_name in zip(tabs, tab_names):
        with tab:
            metric_dict = inverted_all_results[metric_name_to_key[tab_name]]
            aggregated_metrics = {
                model_name: sum(model_metrics[model_name] for model_metrics in metric_dict.values()) / len(metric_dict)
                for model_name in model_key_to_name.keys()
            }        
            # Display aggregated metrics
            st.write(f"#### Aggregated {tab_name} (Average over all queries)")            
            agg_df = inverted_metric_to_dataframe(aggregated_metrics)
            st.dataframe(agg_df, height=dataframe_height)
            combined_df = combined_inverted_metric_to_dataframe(metric_dict)
            st.line_chart(combined_df.set_index('Query ID'), height=400)

            # Display combined metrics
            display_compact_metric(st, metric_dict)

            # Display per-query metrics
            for query_id, model_metrics in metric_dict.items():
                st.write(f"#### Query: {query_id}")
                df = inverted_metric_to_dataframe(model_metrics)
                col1, col2 = st.columns([2, 3])
                with col1:
                    st.dataframe(df, height=dataframe_height)
                with col2:
                    df["Model Name"] = [model_name_to_key[model] for model in df["Model Name"]]
                    st.bar_chart(df.set_index('Model Name'))

    with gain_tab:
        col1, col2 = st.columns(2)
        model_names = list(model_key_to_name.values())

        model_name_1 = col1.selectbox("Select Model 1", model_names, index=0)
        model_name_2 = col2.selectbox("Select Model 2", model_names, index=1)
        model_key_1 = model_name_to_key[model_name_1]
        model_key_2 = model_name_to_key[model_name_2]

        metric_key = 'ndcg_at_20'
        st.write(f"### Comparing {model_name_1} and {model_name_2} using Gain with metric {metric_key_to_name[metric_key]}")

        metric_dict = inverted_all_results[metric_key]  
        rows = []
        for query_id, model_metrics in metric_dict.items():
            value_1 = model_metrics[model_key_1]
            value_2 = model_metrics[model_key_2]
            calculated_gain = gain(value_1, value_2)
            rows.append((query_id, value_1, value_2, calculated_gain))
        gain_df = pd.DataFrame(rows, columns=["Query ID", model_name_1, model_name_2, "Gain"])
        st.dataframe(gain_df)