import os
import nltk
import pandas as pd
import numpy as np
import streamlit as st


direct_index_path = "direct_index.txt"
inverted_index_path = "inverted_index.txt"
queries_path = "queries.txt"
bool_queries_path = "bool_queries.txt"

class EmptyStemmer():
    def stem(self, word): 
        return word
    
empty_stemmer = EmptyStemmer()
porter_stemmer = nltk.PorterStemmer()
lancaster_stemmer = nltk.LancasterStemmer()
snowball_stemmer = nltk.SnowballStemmer('english')
default_regexp = r'\w+'

def get_stemmer(name):
    if name == "None": return empty_stemmer
    elif name == "Porter": return porter_stemmer
    elif name == "Lancaster": return lancaster_stemmer
    elif name == "Snowball": return snowball_stemmer
class Config:
    def __init__(self, regexp, stemmer, remove_stopwords):
        self.regexp = regexp
        self.stemmer = stemmer if not isinstance(stemmer, str) else get_stemmer(stemmer)
        self.remove_stopwords = remove_stopwords
    def get_stemmer_name(self):
        if isinstance(self.stemmer, EmptyStemmer): return "None"
        elif isinstance(self.stemmer, nltk.PorterStemmer): return "Porter"
        elif isinstance(self.stemmer, nltk.LancasterStemmer): return "Lancaster"
        elif isinstance(self.stemmer, nltk.SnowballStemmer): return "Snowball"

class TermData:
    def __init__(self, frequency, weight):
        self.frequency = frequency
        self.weight = weight

def load_index_files():
    direct_index, inverted_index = {}, {}
    with open(direct_index_path, "r", encoding="utf-8") as index:
        for line in index:
            doc_id, term, term_frequency, weight = line.strip().split()
            term_frequency = int(term_frequency)
            weight = float(weight)
            if doc_id not in direct_index:
                direct_index[doc_id] = {}
            direct_index[doc_id][term] = TermData(term_frequency, weight)
            if term not in inverted_index:
                inverted_index[term] = {}
            inverted_index[term][doc_id] = TermData(term_frequency, weight)
    return direct_index, inverted_index
def load_queries_file(path):
    queries = {}
    with open(path, "r", encoding="utf-8") as query_file:
        for line in query_file:
            name, content = line.strip().split(" : ", 1)
            queries[name] = content.split()
    return queries

def convert_result_to_dataframe(results):
    return pd.DataFrame(results, columns=["Query", "Document", "Score"]).sort_values(by=["Query", "Score"], ascending=[True, False])

def get_doc_vector(collection_terms, doc_terms):
    vector = np.zeros_like(collection_terms, dtype=float)
    for i, term in enumerate(collection_terms):
        if term in doc_terms:
            vector[i] = doc_terms[term].weight
    return vector
def get_query_vector(collection_terms, query_terms):
    vector = np.zeros_like(collection_terms, dtype=float)
    for i, term in enumerate(collection_terms):
        if term in query_terms:
            vector[i] = 1
    return vector

results_path = "results"
def save_result(name, results):
    results.to_csv(f"{results_path}/{name}.csv", index=False)

def load_results():
    results = {}
    for file in os.listdir(results_path):
        name = os.path.splitext(file)[0]
        df = pd.read_csv(os.path.join(results_path, file))
        results[name] = df
    return results

