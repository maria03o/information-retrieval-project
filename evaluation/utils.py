
from evaluation import *

class Metrics:
    def __init__(self):
        self.precisions = {}

def all_metrics(rankings, relevant_docs):
    metrics = Metrics()
    metrics.precisions = precision_all(rankings, relevant_docs)
    return metrics
