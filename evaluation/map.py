from . import precision_at_k, recall_at_k
# def precision_at_rank(ranking, relevant_docs, rank):
#   """
#   compute precision at a specific rank position 
#   args : 
#     ranking 
#     relevant_docs 
#     rank
#   returns : 
#     float : precision   
  
#   """
#   if rank <=0 or rank > len(ranking):
#      return 0.0
#   ranked_doc_ids = [doc_id for doc_id , _ in ranking[:rank]]
#   rel_ret = sum(1 for doc_id in ranked_doc_ids if doc_id in relevant_docs)
#   return rel_ret/rank 


# def recall_at_rank(ranking, relevant_docs, rank):
#    """
#    compute recall at a specific position 
#    args : 
#      ranking 
#      relevant_docs 
#      rank 
#     return :
#      float : recall at a rank position 
#    """
#    if not relevant_docs :
#       return 0.0 
#    if rank <= 0 or rank>len(ranking) : 
#       rank = len(ranking)
#    ranked_doc_ids = [doc_id for doc_id , _ in ranking[:rank]]
#    rel_ret = sum(1 for doc_id in ranked_doc_ids if doc_id in relevant_docs)
#    return rel_ret/len(relevant_docs)

def avg_precision(ranking, relevant_docs):
   """
   compute avg precision (AP) for a single query 
   process : 
     precision is calculated at each position where a relevant document is found 
     then avg over the total number of relevant documents 
   args :
     ranking 
     relevant_docs 
   returns : 
     float : avg precision value   

   """
   if not relevant_docs or not ranking : 
      return 0.0 
   ranked_doc_ids = [doc_id for doc_id , _ in ranking]
   # calculate prec at each position where a relevant doc appears 
   precision_sum =0.0 
   num_relevant_found = 0 
   for rank , doc_id in enumerate(ranked_doc_ids,start=1):
      if doc_id in relevant_docs:
         precision_at_pos = precision_at_k(ranking, relevant_docs, rank)
         precision_sum += precision_at_pos
         num_relevant_found +=1 
   return precision_sum/len(relevant_docs) 


def ap_all(rankings, relevant_docs_per_q):
   """
   compute avg precision for all queries 
   args : 
     ranking(dict) : {query_id:[(doc_id,score) ...],...}
     relevant_docs_per_query (dict) : {query_id : set/list of relevant doc_ids , ...}
   returns : 
   dict : {query_id : ap_value}  
   """
   if not rankings or not relevant_docs_per_q:
      return {}
   aps = {}
   for query_id , ranking in rankings.items():
      relevant_docs = relevant_docs_per_q.get(query_id,set())
      ap = avg_precision(ranking,relevant_docs) 
      aps[query_id] = ap

   return aps


def mean_avg_precision(rankings, relevant_docs_per_q):
   """
   compute MAP acorss multiple queries
   args : 
     rankings(dict) : {query_id : [(doc_id,score),...]...}
     relevant_docs_per_query (dict): {query_id: set/list of relevant doc_ids, ...}
   returns : 
   float MAP value across all queries   
   """
   if not rankings or not relevant_docs_per_q:
      return 0.0 
   aps = ap_all(rankings,relevant_docs_per_q)
   return sum(aps.values())/len(aps) if aps else 0.0 
