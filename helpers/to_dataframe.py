
import pandas as pd


def doc_term_to_dataframe(doc_term):
    """
    Convert a document-term dictionary to a pandas DataFrame.
    :param doc_term: A dictionary of the form {doc_id: {term: (tf, tfidf)}}
    :return : A pandas DataFrame with columns ['doc_id', 'term', 'tf', 'tfidf']
    """
    rows = []
    for doc_id, terms in doc_term.items():
        for term, (tf, tfidf) in terms.items():
            rows.append((doc_id, term, tf, tfidf))
    df = pd.DataFrame(rows, columns=['doc_id', 'term', 'tf', 'tfidf'])
    return df

def inverted_index_to_dataframe(inverted_index):
    """
    Convert an inverted index dictionary to a pandas DataFrame.
    :param inverted_index: A dictionary of the form {term: {doc_id: (tf, tfidf)}}
    :return : A pandas DataFrame with columns ['term', 'doc_id', 'tf', 'tfidf']
    """
    rows = []
    for term, docs in inverted_index.items():
        for doc_id, (tf, tfidf) in docs.items():
            rows.append((term, doc_id, tf, tfidf))
    df = pd.DataFrame(rows, columns=['term', 'doc_id', 'tf', 'tfidf'])
    return df

def queries_to_dataframe(queries):
    """
    Convert a queries dictionary to a pandas DataFrame.
    :param queries: A dictionary of the form {query_id: [terms]}
    :return : A pandas DataFrame with columns ['query_id', 'terms']
    """
    rows = []
    for query_id, terms in queries.items():
        rows.append((query_id, ' '.join(terms)))
    df = pd.DataFrame(rows, columns=['query_id', 'terms'])
    return df

def relevance_to_dataframe(relevance):
    """
    Convert a relevance dictionary to a pandas DataFrame.
    :param relevance: A dictionary of the form {query_id: [doc_ids]}
    :return : A pandas DataFrame with columns ['query_id', 'doc_id']
    """
    rows = []
    for query_id, doc_ids in relevance.items():
        for doc_id in doc_ids:
            rows.append((query_id, doc_id))
    df = pd.DataFrame(rows, columns=['query_id', 'doc_id'])
    return df

def ranking_to_dataframe(rankings):
    """
    Convert a rankings dictionary to a pandas DataFrame.
    :param rankings: A dictionary of the form {query_id: [(doc_id, score), ...]}
    :return : A pandas DataFrame with columns ['query_id', 'doc_id', 'score', 'rank']
    """
    rows = []
    for query_id, ranked_docs in rankings.items():
        for (doc_id, score) in ranked_docs:
            rows.append((query_id, doc_id, score))
    df = pd.DataFrame(rows, columns=['query_id', 'doc_id', 'score'])
    return df

def metric_to_dataframe(metrics):
    """
    Convert a metrics dictionary to a pandas DataFrame.
    :param metrics: A dictionary of the form {query_id: metric_value}
    :return : A pandas DataFrame with columns ['query_id', 'metric_value']
    """
    rows = []
    for query_id, metric_value in metrics.items():
        rows.append((query_id, metric_value))
    df = pd.DataFrame(rows, columns=['query_id', 'metric_value'])
    return df

def inverted_metric_to_dataframe(inverted_metrics):
    """
    Convert an inverted metrics dictionary to a pandas DataFrame.
    :param inverted_metrics: A dictionary of the form {query_id: {model_name: metric_value}}
    :return : A pandas DataFrame with columns ['query_id', 'model_name', 'metric_value']
    """
    rows = []
    for query_id, model_metrics in inverted_metrics.items():
        for model_name, metric_value in model_metrics.items():
            rows.append((query_id, model_name, metric_value))
    df = pd.DataFrame(rows, columns=['query_id', 'model_name', 'metric_value'])
    return df