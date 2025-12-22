# TODO: Implement recall metric functions
# def calculate_recall(retrieved_docs, relevant_docs):
#     """
#     Calculate Recall
#     Recall = |Retrieved ∩ Relevant| / |Relevant|
    
#     Args:
#         retrieved_docs: set or list of retrieved document IDs
#         relevant_docs: set of relevant document IDs
    
#     Returns:
#         float: Recall score between 0 and 1
#     """
#     if len(relevant_docs) == 0:
#         return 0.0
    
#     retrieved_set = set(retrieved_docs)
#     relevant_set = set(relevant_docs)
    
#     intersection = retrieved_set & relevant_set
    
#     recall = len(intersection) / len(relevant_set)
#     return recall


def recall(ranking, relevant_docs):
    """
    Compute recall for a single query.

    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set or list of relevant document IDs

    Returns:
        float: Recall value (between 0 and 1)
    """

    if not relevant_docs:
        return 0.0

    retrieved_docs = {doc_id for doc_id, _ in ranking}
    relevant_docs = set(relevant_docs)

    return len(retrieved_docs & relevant_docs) / len(relevant_docs)


def recall_all(rankings, relevant_docs):
    """
    Compute recall for all queries.

    Args: 
        rankings (dict): {query_id: [(doc_id, score), ...]}
        relevant_docs: (dict): {query_id: set of relevant doc_ids}
    Returns:
        dict: {query_id: recall_value}
    """
    results = {}

    for qid, ranking in rankings.items():
        rel_docs = relevant_docs.get(qid, set())
        p = recall(ranking, rel_docs)
        results[qid] = p

    return results
