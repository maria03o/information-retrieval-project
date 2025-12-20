from evaluation.map import recall_at_rank , precision_at_rank
def interpolated_avg_precision(ranking,relevant_docs):
    """
    compute interpolated avg precision for a single query 

    use standard recall levals like in le cour 
    args : 
      ranking(list of tulipes):[(doc_id,score),...] in ranked order
      relevant_docs (set of list ): set of list of relevant document IDs 
   returns : 
      float : interpolated avg precision value    

    """
    if not relevant_docs or not ranking : 
        return 0.0 
    recall_levels = [i*0.1 for i in range(11)]
    recall_precision_pairs = []
    ranked_doc_ids = [doc_id for doc_id , _ in ranking]

    for rank in range(1,len(ranking)+1):
        recall = recall_at_rank(ranking , relevant_docs , rank)
        precision = precision_at_rank(ranking,relevant_docs,rank)
        recall_precision_pairs.append((recall,precision))

    interpolated_precisions = []     
    
    for recall_level in recall_levels : 
        max_p = 0.0 
        for recall , precision in recall_precision_pairs : 
            if recall >= recall_level : 
                max_p = max(max_p,precision)
        interpolated_precisions.append(max_p)
    return sum(interpolated_precisions)/len(interpolated_precisions)







def interpolated_ap_all(rankings , relevant_docs_per_q):
    """
    compute interpolated avg precision ( IAP) for all queires 
    args : 
      rankings(dict): {query_id : [(doc_id , score ), ...],...}
      relevant_docs_per_q (dict) : 
   returns : 
      dict : { query_id ; iap_value }

    
    """
    if not rankings or not relevant_docs_per_q:
        return  {}
    iaps = {}

    for query_id , ranking in rankings.items():
        relevant_docs = relevant_docs_per_q.get(query_id,set())
        iap = interpolated_avg_precision(ranking,relevant_docs)
        iaps[query_id]= iap
    return iaps










def interpolated_mean_avg_precision(rankings,relevant_docs_per_q):
    """
    compute interpolated mean avrg precision across multiple queries
    args : 
      rankings (dict) 
      relevant_docs_per_q 
   returns : 
      float : interpolated MAP    
    
    """
    if not rankings or not relevant_docs_per_q : 
        return 0.0 
    iaps = interpolated_ap_all(rankings,relevant_docs_per_q)
    return sum(iaps.values())/len(iaps) if iaps else 0.0 

 
    

