# TODO: Implement rr metric functions
def reciprocal_rank(ranking, relevant_docs):
    """
    Compute Reciprocal Rank for a single query.
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set or list of relevant document IDs
    
    Returns:
        float: RR value (1/rank of first relevant doc, or 0 if none found)
    """
    if not ranking:
        return 0.0
    
    # Extract only doc_ids
    ranked_doc_ids = [doc_id for doc_id, _ in ranking]
    
    # Find first relevant document
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if doc_id in relevant_docs:
            return 1.0 / rank
    
    return 0.0


def reciprocal_rank_all(rankings, relevant_docs):
    """
    Calculate Reciprocal Rank for all queries.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevants (dict): {query_id: set of relevant doc_ids} for all queries
    
    Returns:
        dict: {query_id: rr_score} for all queries
    """
    results = {}
    
    for qid, ranking in rankings.items():
        rel_docs = relevant_docs.get(qid, set())
        p = reciprocal_rank(ranking, rel_docs)
        results[qid] = p
    
    return results