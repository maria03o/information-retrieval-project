
from helpers.to_dataframe import metric_to_dataframe, precision_recall_to_dataframe, ranking_to_dataframe
from evaluation import metric_key_to_name, precision_recall_curve, interpolated_precision_recall_curve


def highlight_relevant(relevance, color):
    def highlight_rows(row):
        query_id = row["Query ID"]
        relevant_docs = relevance.get(query_id, set())
        if row["Doc ID"] in relevant_docs:
            return [f"background-color: {color}"] * len(row)
        return [""] * len(row)
    return highlight_rows
def display_rankings(st, rankings, relevance):
    st.subheader("Rankings")
    df = ranking_to_dataframe(rankings)
    # if st.get_option("theme.base") == "dark":
    color = "#082908"
    # else:
        # color = "#84dc84"
    df = df.style.apply(highlight_relevant(relevance, color), axis=1)
    st.dataframe(df)


def display_metric(st, metric_key, metric_value):
    """
    Display a single metric showing :
    - the average value over all queries
    - the table of values per query
    - a line chart of values per query
    :param st: streamlit object
    :param metric_key: (str) key of the metric
    :param metric_value: (dict) {query_id: metric_value}
    :return: None
    """
    metric_name = metric_key_to_name[metric_key]
    aggregated_value = sum(metric_value.values()) / len(metric_value)
    st.write(f"#### {metric_name} (Average over all queries) : {aggregated_value:.5f}")
    df = metric_to_dataframe(metric_value)

    col1, col2 = st.columns([2, 3])

    with col1:
        st.dataframe(df)

    with col2:
        st.line_chart(df.set_index('Query ID'))

def display_precision_recall_curve(st, precision_values, recall_values):
    """
    Display the precision-recall curve using Streamlit.

    :param st: Streamlit object
    :param precision_values: (dict) {query_id: precision_value}
    :param recall_values: (dict) {query_id: recall_value}
    :return: None
    """
    precision_recall_df = precision_recall_to_dataframe(precision_values, recall_values)
    st.write("#### Precision-Recall Curve")
    st.line_chart(precision_recall_df, height=400)

def display_all_curves(st, rankings, relevance):
    """
    Display all curves (Precision-Recall and Interpolated Precision-Recall) for the given rankings and relevance.    
    
    :param rankings: (dict) {query_id: {doc_id: score}}
    :param relevance: (dict) {query_id: set of relevant doc_ids}
    :return: None 
    """
    for query_id, ranking in rankings.items():
        st.write(f"### Query: {query_id}")
        pr_curve_col, ipr_curve_col = st.columns(2)
        with pr_curve_col:
            recall_values, precision_values = precision_recall_curve(ranking, relevance.get(query_id, set()))
            precision_recall_df = precision_recall_to_dataframe(precision_values, recall_values)
            st.write("#### Precision-Recall Curve")
            st.line_chart(precision_recall_df, height=400)
        with ipr_curve_col:
            standard_recall_values, interpolated_precision_values = interpolated_precision_recall_curve(recall_values, precision_values)
            ipr_curve_df = precision_recall_to_dataframe(interpolated_precision_values, standard_recall_values)
            st.write("#### Interpolated Precision-Recall Curve")
            st.line_chart(ipr_curve_df, height=400)

def display_all_metrics(st, metrics):
    """
    :param metrics: (dict) {metric_key: {query_id: metric_value}}
    :return: None 
    """
    for metric_key, metric_value in metrics.items():
        display_metric(st, metric_key, metric_value)
    display_precision_recall_curve(st, metrics['precision'], metrics['recall'])

def display_model_ui(st, results, relevance, model_name):
    """Showing everything"""
    rankings_tab, metrics_tab, curves_tab = st.tabs(["Rankings", "Metrics", "Curves"])
    with rankings_tab:
        display_rankings(st, results.rankings, relevance)
    with metrics_tab:
        display_all_metrics(st, results.metrics)
    with curves_tab:
        display_all_curves(st, results.rankings, relevance)
        # st.write("### Not implemented yet")

    """Using Expanders"""
    # with st.expander(f"Rankings", expanded=True):
    #     display_rankings(st, results.rankings, relevance)
    # with st.expander(f"Metrics", expanded=False):
    #     display_all_metrics(st, results.metrics)
    # with st.expander(f"Curves", expanded=False):
    #     st.write("### Not implemented yet")

    """Using Tabs and Buttons to load on demand"""
    # rankings_tab, metrics_tab, curves_tab = st.tabs(["Rankings", "Metrics", "Curves"])
    # with rankings_tab:
    #     if st.button(f"Load Rankings", key=f"{model_name}_rankings_button"):
    #         display_rankings(st, results.rankings, relevance)
    # with metrics_tab:
    #     if st.button(f"Load Metrics", key=f"{model_name}_metrics_button"):
    #         display_all_metrics(st, results.metrics)
    # with curves_tab:
    #     st.write("### Not implemented yet")