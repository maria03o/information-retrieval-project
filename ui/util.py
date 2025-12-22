
from helpers.to_dataframe import metric_to_dataframe, precision_recall_to_dataframe, ranking_to_dataframe
from evaluation import metric_key_to_name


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

def display_all_metrics(st, metrics):
    """
    :param metrics: (dict) {metric_key: {query_id: metric_value}}
    :return: None 
    """
    for metric_key, metric_value in metrics.items():
        display_metric(st, metric_key, metric_value)
    display_precision_recall_curve(st, metrics['precision'], metrics['recall'])

def display_model_ui(st, results, relevance):
    display_rankings(st, results.rankings, relevance)
    display_all_metrics(st, results.metrics)