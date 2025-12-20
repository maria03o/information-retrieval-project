
from helpers.to_dataframe import metric_to_dataframe

def main(st, queries_metric):
    st.header("Precision")
    metrics_df = metric_to_dataframe(queries_metric)
    st.dataframe(metrics_df)
    