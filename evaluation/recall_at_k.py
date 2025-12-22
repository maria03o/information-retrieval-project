def recall_at_k(ranking, relevant_docs, k=None):
    """
    Compute Recall@K for a single query.

    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): relevant document IDs
        k (int, optional): cutoff (K). If None, full ranking is used.

    Returns:
        float: Recall@K value
    """

    if not relevant_docs:
        return 0.0

    if k is None:
        retrieved_docs = {doc_id for doc_id, _ in ranking}
    else:
        retrieved_docs = {doc_id for doc_id, _ in ranking[:k]}

    relevant_docs = set(relevant_docs)

    return len(retrieved_docs & relevant_docs) / len(relevant_docs)


def recall_at_k_all(rankings, relevance, k=None):
    """
    Compute Recall@K for all queries.

    Args:
        rankings (dict): {qid: [(doc_id, score), ...]}
        relevance (dict): {qid: set of relevant doc_ids}
        k (int, optional): cutoff

    Returns:
        dict: {qid: recall_value}
    """

    results = {}

    for qid, ranking in rankings.items():
        rel_docs = relevance.get(qid, set())
        results[qid] = recall_at_k(ranking, rel_docs, k)

    return results
