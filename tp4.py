
import util
import streamlit as st
import pandas as pd
from math import log10

def log(x):
    return log10(x)

def bir_with_learning(direct_index, inverted_index, relevant_docs, query_terms):
    # relevant_docs: set or list of relevant document ids for the query
    N = len(direct_index)
    R = len(relevant_docs)
    scores = {}
    for doc, terms in direct_index.items():
        score = 0.0
        for term in query_terms:
            if term in terms:
                n = len(inverted_index[term])
                r = sum(1 for d in relevant_docs if d in inverted_index[term])
                numerator = (r + 0.5) / (R - r + 0.5)
                denominator = (n - r + 0.5) / (N - n - R + r + 0.5)
                score += log(numerator / denominator)
        scores[doc] = score
    return scores

def bir_without_learning(direct_index, inverted_index, query_terms):
    # relevent_docs: set or list of relevant document ids for the query
    N = len(direct_index)
    scores = {}
    for doc, terms in direct_index.items():
        score = 0.0
        for term in query_terms:
            if term in terms:
                n = len(inverted_index[term])
                numerator = N - n + 0.5
                denominator = n + 0.5
                score += log(numerator / denominator)
        scores[doc] = score
    return scores

def weighted_bir_with_learning(direct_index, inverted_index, relevant_docs, query_terms):
    # relevant_docs: set or list of relevant document ids for the query
    N = len(direct_index)
    R = len(relevant_docs)
    scores = {}
    for doc, terms in direct_index.items():
        score = 0.0
        for term in query_terms:
            if term in terms:
                n = len(inverted_index[term])
                r = sum(1 for d in relevant_docs if d in inverted_index[term])
                numerator = (r + 0.5) / (R - r + 0.5)
                denominator = (n - r + 0.5) / (N - n - R + r + 0.5)
                score += direct_index[doc][term].weight * log(numerator / denominator)
        scores[doc] = score
    return scores

def weighted_bir_without_learning(direct_index, inverted_index, query_terms):
    # relevent_docs: set or list of relevant document ids for the query
    N = len(direct_index)
    scores = {}
    for doc, terms in direct_index.items():
        score = 0.0
        for term in query_terms:
            if term in terms:
                n = len(inverted_index[term])
                numerator = N - n + 0.5
                denominator = n + 0.5
                score += direct_index[doc][term].weight * log(numerator / denominator)
        scores[doc] = score
    return scores

def bm25(direct_index, inverted_index, k1, b, query_terms):
    # relevent_docs: set or list of relevant document ids for the query
    N = len(direct_index)
    avdl = sum(len(terms) for terms in direct_index.values()) / N
    scores = {}
    for doc, terms in direct_index.items():
        score = 0.0
        for term in query_terms:
            if term in terms:
                n = len(inverted_index[term])
                numerator = N - n + 0.5
                denominator = n + 0.5
                weight_numerator = direct_index[doc][term].frequency * (k1 + 1)
                weight_denominator = direct_index[doc][term].frequency + k1 * (1 - b + b * (len(terms) / avdl))
                score += log(numerator / denominator) * (weight_numerator / weight_denominator)
        scores[doc] = score
    return scores


def main(st, direct_index, inverted_index, queries):
    st.title("TP4 - BIR Models")

    bir_with_learning_tab, bir_without_learning_tab, weighted_bir_with_learning_tab, weighted_bir_without_learning_tab, bm25_tab = st.tabs([
        "BIR with Learning",
        "BIR without Learning",
        "Weighted BIR with Learning",
        "Weighted BIR without Learning",
        "BM25"
    ])

    def run_model(tab, model_func, model_name, file_name, *args):
        with tab:
            results = []
            for name, terms in queries.items():
                # For demonstration, we assume an empty set of relevant documents
                scores = model_func(direct_index, inverted_index, *args, terms)
                for doc, score in scores.items():
                    results.append((name, doc, score))
            st.subheader(f"{model_name} Results")
            df = util.convert_result_to_dataframe(results)
            st.dataframe(df)
            util.save_result(file_name, df)

    relevant_docs = set(["D1"])

    with bir_with_learning_tab:
        run_model(bir_with_learning_tab, bir_with_learning, "BIR with Learning", "bir_with_learning", relevant_docs)

    with bir_without_learning_tab:
        run_model(bir_without_learning_tab, bir_without_learning, "BIR without Learning", "bir_without_learning")

    with weighted_bir_with_learning_tab:
        run_model(weighted_bir_with_learning_tab, weighted_bir_with_learning, "Weighted BIR with Learning", "weighted_bir_with_learning", relevant_docs)

    with weighted_bir_without_learning_tab:
        run_model(weighted_bir_without_learning_tab, weighted_bir_without_learning, "Weighted BIR without Learning", "weighted_bir_without_learning")

    with bm25_tab:
        st.markdown("**Frequency Saturation (k1)**")
        k1 = st.slider("BM25 k1", label_visibility="collapsed", min_value=0.0, max_value=3.0, value=1.5)
        st.markdown("**Document Length Normalization (b)**")
        b = st.slider("BM25 b", label_visibility="collapsed", min_value=0.0, max_value=1.0, value=0.75)
        run_model(bm25_tab, bm25, "BM25", "bm25", k1, b)

if __name__ == "__main__":
    print("This is TP4")

    direct_index, inverted_index = util.load_index_files()
    queries = util.load_queries_file(util.queries_path)

    st.set_page_config(
        page_title="TP4",
        page_icon="🌟",
        layout="wide", 
    )

    main(st, direct_index, inverted_index, queries)