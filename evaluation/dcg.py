# TODO: Implement dcg metric functions
import math
def dcg_at_k(ranking, relevant_docs, k=20):
    """
    Compute Discounted Cumulative Gain at k for a single query.
    
    Args:
        ranking (list of tuples): [(doc_id, score), ...] in ranked order
        relevant_docs (set or list): Set or list of relevant document IDs
        k (int): Cutoff position (default=20)
    
    Returns:
        float: DCG@k value
    """
    if not ranking:
        return 0.0
    
    # Extract only doc_ids
    ranked_doc_ids = [doc_id for doc_id, _ in ranking]
    
    # Calculate DCG@k
    dcg = 0.0
    for i in range(min(k, len(ranked_doc_ids))):
        doc_id = ranked_doc_ids[i]
        if doc_id in relevant_docs:
            # rel = 1 if relevant, 0 otherwise
            # DCG formula: sum(rel_i / log2(i + 2)) where i starts at 0
            dcg += 1.0 / (math.log2(i + 2))
    
    return dcg


def dcg_at_k_all(model_rankings, relevants, k=20):
    """
    Calculate DCG@k for all queries.
    
    Args:
        model_rankings (dict): {query_id: [(doc_id, score), ...]} for all queries
        relevants (dict): {query_id: set of relevant doc_ids} for all queries
        k (int): Cutoff position (default=20)
    
    Returns:
        dict: {query_id: rr_score} for all queries
    """
    results = {}
    
    for qid in sorted(model_rankings.keys()):
        if qid in relevants:
            ranking = model_rankings[qid]
            relevant_docs = relevants[qid]
            dcg = dcg_at_k(ranking, relevant_docs, k)
            results[qid]=dcg
    
    return results