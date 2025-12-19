from helpers.load import *
from retrieval_models import *
from retrieval_models.utils import *


if __name__ == "__main__":
    # Load data
    doc_term = load_doc_term_csv('./data/doc_term.csv')
    inverted_index = load_inverted_index_csv('./data/inverted_index.csv')
    queries = load_preprocessed_queries_csv('./data/queries.csv')
    relevance = load_relevance_csv('./data/relevance.csv')
    
    
    W, _, _ = build_binary_matrix(doc_term)

    print(f"Loaded {len(doc_term)} documents")
    print(f"Loaded {len(inverted_index)} terms in inverted index")
    print(f"Loaded {len(queries)} queries")
    print(f"Loaded relevance judgments for {len(relevance)} queries")

    # ----------------------
    # VSM Test
    # ----------------------
    first_qid = list(queries.keys())[0]
    processed_query = queries[first_qid]

    print(f"\nTesting VSM on Query {first_qid}: {' '.join(processed_query)}")

    ranked_results = vsm(inverted_index, doc_term, processed_query, sim='cosine')

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (doc_id, score) in enumerate(ranked_results[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<10.4f}")

    # ----------------------
    # LSI Test
    # ----------------------
    print(f"\nTesting LSI on Query {first_qid}: {' '.join(processed_query)}")

    single_query = {first_qid: processed_query}
    lsi_similarities, terms, docs = lsi(inverted_index, single_query, k=100)
    lsi_results = lsi_similarities[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (doc_id, score) in enumerate(list(lsi_results.items())[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<10.4f}")

    # ----------------------
    # BIR Test
    # ----------------------
    print(f"\nTesting BIR (Binary, no relevance) on Query {first_qid}: {' '.join(processed_query)}")

    bir_rankings = bir(
        inverted_index, 
        doc_term, 
        {first_qid: processed_query}, 
        relevance=None, 
        mode="binary", 
        use_relevance=False
    )
    bir_results = bir_rankings[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (doc_id, score) in enumerate(bir_results[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<10.4f}")


    print(f"\nTesting BIR (Extended, no relevance) on Query {first_qid}: {' '.join(processed_query)}")

    bir_rankings = bir(
        inverted_index, 
        doc_term, 
        {first_qid: processed_query}, 
        relevance=None, 
        mode="extended", 
        use_relevance=False
    )
    bir_results = bir_rankings[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (doc_id, score) in enumerate(bir_results[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<10.4f}")
    

    print(f"\nTesting BIR (Boolean, with relevance) on Query {first_qid}: {' '.join(processed_query)}")

    bir_rankings = bir(
        inverted_index, 
        doc_term, 
        {first_qid: processed_query}, 
        relevance=relevance,   # pass the relevance judgments
        mode="boolean",       
        use_relevance=True     # use relevance feedback
    )

    bir_results = bir_rankings[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (doc_id, score) in enumerate(bir_results[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<10.4f}")


    print(f"\nTesting BIR (Extended, with relevance) on Query {first_qid}: {' '.join(processed_query)}")

    bir_rankings = bir(
        inverted_index, 
        doc_term, 
        {first_qid: processed_query}, 
        relevance=relevance,   # pass the relevance judgments
        mode="extended",       
        use_relevance=True     # use relevance feedback
    )

    bir_results = bir_rankings[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (doc_id, score) in enumerate(bir_results[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<10.4f}")

    
    # ----------------------
    # BM25 Test
    # ----------------------
    print(f"\nTesting BM25 on Query {first_qid}: {' '.join(processed_query)}")

    bm25_rankings = bm25(inverted_index, doc_term, {first_qid: processed_query}, k1=1.5, b=0.75)
    bm25_results = bm25_rankings[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<10}")
    print("-" * 30)
    for rank, (doc_id, score) in enumerate(bm25_results[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<10.4f}")


    # ----------------------
    # LM MLE
    # ----------------------
    print(f"\nTesting LM MLE on Query {first_qid}")
    ranking_mle = lm_mle(doc_term, {first_qid: processed_query})[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<15}")
    print("-" * 35)
    for rank, (doc_id, score) in enumerate(ranking_mle[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<15.6f}")

    # ----------------------
    # LM Laplace
    # ----------------------
    print(f"\nTesting LM Laplace on Query {first_qid}")
    ranking_lap = lm_laplace(doc_term, {first_qid: processed_query})[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<15}")
    print("-" * 35)
    for rank, (doc_id, score) in enumerate(ranking_lap[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<15.6f}")

    # ----------------------
    # LM Jelinek-Mercer
    # ----------------------
    print(f"\nTesting LM Jelinek-Mercer on Query {first_qid}")
    ranking_jm = lm_jelinek(doc_term, {first_qid: processed_query})[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<15}")
    print("-" * 35)
    for rank, (doc_id, score) in enumerate(ranking_jm[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<15.6f}")

    # ----------------------
    # LM Dirichlet
    # ----------------------
    print(f"\nTesting LM Dirichlet on Query {first_qid}")
    ranking_dir = lm_dirichlet(doc_term, {first_qid: processed_query})[first_qid]

    print(f"{'Rank':<5} {'DocID':<10} {'Score':<15}")
    print("-" * 35)
    for rank, (doc_id, score) in enumerate(ranking_dir[:10], start=1):
        print(f"{rank:<5} {doc_id:<10} {score:<15.6f}")
