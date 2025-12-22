# TODO: Implement r_precision metric functions
def r_precision(ranking, relevant_docs):
    """
    R-Precision (R = number of relevant documents from MED.REL)
    """

    R = len(relevant_docs)

    if R == 0 or not ranking:
        return 0.0

    top_R_docs = ranking[:R]

    relevant_retrieved = sum(
        1 for doc_id, _ in top_R_docs if doc_id in relevant_docs
    )

    return relevant_retrieved / R


def r_precision_all(rankings, relevant_docs):
    """
    Compute R-Precision for all queries.

    Args:
        rankings (dict): {query_id: [(doc_id, score), ...]}
        relevant_docs (dict): {query_id: set of relevant doc_ids}

    Returns:
        dict: {query_id: r_precision_value}
    """
    r_precisions = {}

    for qid, ranking in rankings.items():
        rel_docs = relevant_docs.get(qid, set())
        r_precisions[qid] = r_precision(ranking, rel_docs)

    return r_precisions