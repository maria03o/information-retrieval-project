
from evaluation import *

class Metrics:
    def __init__(self):
        self.precisions = {}
        self.reciprocal_rank = {}
        self.dcg_at_k = {}
    def get_sub_metric(self, metric_dict, query_ids):
        """
        Extract a sub-dictionary from a metric dictionary for the specified query IDs.

        :param metric_dict: a dictionary mapping query IDs to metric values
        :param query_ids: iterable of query IDs to extract
        """
        return {qid: metric_dict[qid] for qid in query_ids}
    def get_sub_metrics(self, query_ids):
        """
        Extract a sub-dictionary from the metrics for the specified query IDs.

        :param metrics: a Metrics object containing various metric dictionaries
        :param query_ids: iterable of query IDs to extract
        """
        sub_metrics = Metrics()
        sub_metrics.precisions = self.get_sub_metric(self.precisions, query_ids)
        sub_metrics.reciprocal_rank = self.get_sub_metric(self.reciprocal_rank, query_ids)
        sub_metrics.dcg_at_k = self.get_sub_metric(self.dcg_at_k, query_ids)
        return sub_metrics
    

def all_metrics(rankings, relevant_docs):
    metrics = Metrics()
    metrics.precisions = precision_all(rankings, relevant_docs)
    metrics.reciprocal_rank = reciprocal_rank_all(rankings, relevant_docs)
    metrics.dcg_at_k = dcg_at_k_all(rankings, relevant_docs)

    return metrics

metric_key_to_name = {
    'precision': 'Precision',
    'reciprocal_rank': 'Reciprocal Rank',
    'dcg_at_k': 'DCG at k',
}
metric_name_to_key = {v: k for k, v in metric_key_to_name.items()}