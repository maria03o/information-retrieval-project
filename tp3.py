
import math
from collections import defaultdict, deque
import streamlit as st
import util
import pandas as pd
import numpy as np


def build_matrix(vocab, direct_index):
    docs = sorted(direct_index.keys())
    # vocabulary: all terms that appear in any doc
    term_index = {t:i for i,t in enumerate(vocab)}
    doc_index = {d:j for j,d in enumerate(docs)}
    W = np.zeros((len(vocab), len(docs)), dtype=float)
    for d in docs:
        for t, td in direct_index[d].items():
            W[term_index[t], doc_index[d]] = td.weight
    return W, docs


def main(st, direct_index, inverted_index, queries):

    st.title("Latent Semantic Indexing (LSI)")

    vocab = sorted(inverted_index.keys())
    W, docs = build_matrix(vocab, direct_index)
    t,s,d = np.linalg.svd(W,full_matrices=False)
    s = np.diag(s)

    st.markdown("**Number of dimensions to keep (k)**")
    k = st.slider("Number of dimensions (k)", label_visibility="collapsed", min_value=1, max_value=s.shape[0], step=1, value=3)
    s = s[:k,:k]
    t = t[:,:k]
    d = d[:k,:]

    results = []
    for name, terms in queries.items():
        Q = util.get_query_vector(vocab, terms)
        Qnew = Q.T @ t @ np.linalg.inv(s)
        RSV = Qnew @ s**2 @ d 
        for doc, score in zip(docs, RSV):
            results.append((name, doc, score))

    df = util.convert_result_to_dataframe(results)
    st.dataframe(df)
    util.save_result("lsi", df)
        

if __name__ == "__main__":
    print("This is TP3")

    direct_index, inverted_index = util.load_index_files()
    queries = util.load_queries_file(util.queries_path)

    st.set_page_config(
        page_title="TP3",
        page_icon="🌟",
        layout="wide", 
    )

    main(st, direct_index, inverted_index, queries)