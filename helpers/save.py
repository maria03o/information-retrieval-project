import os
import csv
import pickle


def save_doc_term_csv(filepath, term_freqs, tfidf):
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['doc_id', 'term', 'tf', 'tfidf'])
        for doc_id in term_freqs:
            for term in term_freqs[doc_id]:
                writer.writerow([doc_id, term, term_freqs[doc_id][term], tfidf[doc_id][term]])


def save_inverted_index_csv(filepath, term_freqs, tfidf):
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['term', 'doc_id', 'tf', 'tfidf'])
        for doc_id in term_freqs:
            for term in term_freqs[doc_id]:
                writer.writerow([term, doc_id, term_freqs[doc_id][term], tfidf[doc_id][term]])


def save_relevance_csv(filepath, rels):
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'doc_id'])
        for qid, doc_ids in rels.items():
            for doc_id in doc_ids:
                writer.writerow([qid, doc_id])


def save_queries_csv(filepath, pre_queries):
    with open(filepath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['query_id', 'terms'])  # header
        for qid, terms in pre_queries.items():
            writer.writerow([qid, ' '.join(terms)])


def save_rankings_csv(rankings, model_name, output_dir="./rankings"):
    """
    Write rankings to <model_name>.csv

    CSV format:
    qid,rank,doc_id,score

    Sorted by:
    - qid (ascending)
    - rank order already present in rankings (most relevant first)
    """

    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"{model_name}.csv")

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["qid", "rank", "doc_id", "score"])

        for qid in sorted(rankings.keys()):
            for rank, (doc_id, score) in enumerate(rankings[qid], start=1):
                writer.writerow([qid, rank, doc_id, score])

    print(f"Saved rankings to {filepath}")



class Result:
    def __init__(self, rankings, metrics):
        self.rankings = rankings
        self.metrics = metrics


def save_all_results(results):
    """
    Save all results to a pickle file.

    :param results: dict mapping model names to Result objects
    """
    with open("all_results.pkl", "wb") as f:
        pickle.dump(results, f)

def save_inverted_all_results(results):
    """
    Save all results to a pickle file.

    :param results: (dict): {metric_name: {query_id: {model_name: metric_value}}}
    """
    with open("inverted_all_results.pkl", "wb") as f:
        pickle.dump(results, f)



