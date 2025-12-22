from helpers.to_dataframe import inverted_metric_to_dataframe, combined_inverted_metric_to_dataframe, precision_recall_to_dataframe
from evaluation import metric_name_to_key
from retrieval_models import model_key_to_name, model_name_to_key


def main(st, inverted_all_results):
    """
        The display is as follows:
        - Each metric has a tab
        - Each tab displays a table for each query
        - Each table has the metric values for all the models
    """

    tab_names = metric_name_to_key.keys()
    tabs = st.tabs(tab_names)
    dataframe_height = 425

    for tab, tab_name in zip(tabs, tab_names):
        with tab:
            metric_dict = inverted_all_results[metric_name_to_key[tab_name]]
            
            aggregated_metrics = {
                model_name: sum(model_metrics[model_name] for model_metrics in metric_dict.values()) / len(metric_dict)
                for model_name in model_key_to_name.keys()
            }        
            st.write(f"#### Aggregated {tab_name} (Average over all queries)")
            
            agg_df = inverted_metric_to_dataframe(aggregated_metrics)
            st.dataframe(agg_df, height=dataframe_height)
            
            combined_df = combined_inverted_metric_to_dataframe(metric_dict)
            st.line_chart(combined_df.set_index('Query ID'), height=400)

            for query_id, model_metrics in metric_dict.items():
                st.write(f"#### Query: {query_id}")
                df = inverted_metric_to_dataframe(model_metrics)
                col1, col2 = st.columns([2, 3])

                with col1:
                    st.dataframe(df, height=dataframe_height)

                with col2:
                    df["Model Name"] = [model_name_to_key[model] for model in df["Model Name"]]
                    st.bar_chart(df.set_index('Model Name'))
                    # chart = alt.Chart(df).mark_bar().encode(
                    # x=alt.X("Model Name:N", sort=None),  # categorical x-axis
                    #     y="Metric Value:Q"
                    # ).properties(height=400)
                    # st.altair_chart(chart, use_container_width=True)

