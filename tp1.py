
import collections
from math import log10
from pathlib import Path
import nltk
import streamlit as st
import json
from util import *
import pandas as pd


def tokenize_text(text, config):
    tokenizer = nltk.RegexpTokenizer(config.regexp)
    tokens = tokenizer.tokenize(text.lower())
    if config.remove_stopwords:
        stopwords = set(nltk.corpus.stopwords.words('english'))
        tokens = [token for token in tokens if token not in stopwords]
    stemmed_tokens = [config.stemmer.stem(token) for token in tokens]
    return stemmed_tokens

def tokenize_bool_query(query, config):
    # query is a string with special boolean operators : AND, OR, NOT, (, )
    # we need to tokenize it while preserving these operators
    boolean_operators = ("AND", "OR", "NOT", "(", ")")
    tokenizer = nltk.RegexpTokenizer(rf'{config.regexp}|AND|OR|NOT|\(|\)')
    tokens = tokenizer.tokenize(query)
    if config.remove_stopwords:
        stopwords = set(nltk.corpus.stopwords.words('english'))
        tokens = [token for token in tokens if token not in stopwords or token in boolean_operators]
    stemmed_tokens = []
    for token in tokens:
        if token in boolean_operators:
            stemmed_tokens.append(token)
        else:
            stemmed_tokens.append(config.stemmer.stem(token.lower()))
    return stemmed_tokens


def generate_index_files(documents, config):
    number_of_documents_per_term = {}
    term_frequency_per_document = {}
    for doc_id, content in documents.items():
        words = content.split()
        terms = tokenize_text(content, config)

        frequency = collections.OrderedDict(sorted(nltk.FreqDist(terms).items()))
        max_freq = max(frequency.values())
        term_frequency_per_document[doc_id] = frequency

        for term in frequency.keys():
                number_of_documents_per_term[term] = number_of_documents_per_term.get(term, 0) + 1

    with open(direct_index_path, "w", encoding="utf-8") as index_file, open(inverted_index_path, "w", encoding="utf-8") as inverted_index_file:
        for doc in documents.keys():
            max_freq = max(term_frequency_per_document[doc].values())
            for term in term_frequency_per_document[doc].keys():
                term_frequency = term_frequency_per_document[doc][term]
                weight = (term_frequency / max_freq) * log10((len(documents) / number_of_documents_per_term[term]) + 1)
                index_file.write(f"{doc} {term} {term_frequency} {weight}\n")
                inverted_index_file.write(f"{term} {doc} {term_frequency} {weight}\n")
def generate_queries_file(queries, config):
    with open(queries_path, "w", encoding="utf-8") as query_file:
        for name, content in queries.items():
            tokens = tokenize_text(content, config)
            query_file.write(f"{name} : {' '.join(tokens)}\n")
def generate_bool_queries_file(queries, config):
    with open(bool_queries_path, "w", encoding="utf-8") as query_file:
        for name, content in queries.items():
            tokens = tokenize_bool_query(content, config)
            query_file.write(f"{name} : {' '.join(tokens)}\n")

def convert_index_to_dataframe(index, direct=True):
    rows = []
    for key1, subdict in index.items():
        for key2, data in subdict.items():
            rows.append((key1, key2, data.frequency, data.weight))
    df = pd.DataFrame(rows, columns=["Document" if direct else "Term", "Term" if direct else "Document", "Term Frequency", "Weight"])
    return df
def convert_queries_to_dataframe(queries, processed_queries):
    rows = []
    for name, content in queries.items():
        rows.append((name, content, ' '.join(processed_queries[name])))
    df = pd.DataFrame(rows, columns=["Query Name", "Original Content", "Processed Content"])
    return df


def main(st):

    st.title("Text Tokenization and Stemming")
    file_loading_col, option_col = st.columns([2, 1])

    option_col.subheader("Processing Options")
    config = Config(
        option_col.text_input("Regular Expression for Tokenization", value=default_regexp),
        get_stemmer(option_col.selectbox("Select Stemmer", ["None", "Porter", "Lancaster", "Snowball"], index=1)),
        option_col.checkbox("Remove Stopwords", value=True),
    )

    file_loading_col.markdown("**Upload Documents**")
    files = file_loading_col.file_uploader("Upload Documents", accept_multiple_files=True, label_visibility='collapsed')
    documents = {}
    if files is not None and len(files) > 0:
        file_loading_col.write(f"Uploaded {len(files)} files.")
        for uploaded_file in files:
            content = uploaded_file.read().decode("utf-8")
            name = Path(uploaded_file.name).stem.upper()
            documents[name] = content
        file_loading_col.write(f"**{', '.join(documents.keys())}**")

        generate_index_files(documents, config)
        st.success("Index files generated: direct_index.txt and inverted_index.txt")
        direct_index, inverted_index = load_index_files()
        st.write("Direct Index:")
        st.dataframe(convert_index_to_dataframe(direct_index, direct=True))
        st.write("Inverted Index:")
        st.dataframe(convert_index_to_dataframe(inverted_index, direct=False))
    
    # if file_loading_col.button("Generate Index Files") and documents:

    def load_queries_from_file(file):
        content = file.read().decode("utf-8")
        queries = {}
        for line in content.strip().split("\n"):
            name, query = line.split(":", 1)
            queries[name.strip()] = query.strip()
        st.write(f"Loaded {len(queries)} queries.")
        return queries
    def handle_queries(queries, config, bool_queries):
        if bool_queries:
            generate_bool_queries_file(queries, config)
            processed_queries = load_queries_file(bool_queries_path)
        else:
            generate_queries_file(queries, config)
            processed_queries = load_queries_file(queries_path)
        st.success("Queries file generated")
        st.write("Porcessed Queries:")
        st.dataframe(convert_queries_to_dataframe(queries, processed_queries))

    st.divider()
    st.markdown("**Upload Queries**")
    file = st.file_uploader("B", label_visibility='collapsed')
    if file is not None:
        queries = load_queries_from_file(file)
        handle_queries(queries, config, bool_queries=False)
    # if st.button("Generate Query File"):

    
    st.divider()
    st.markdown("**Upload Boolean Queries**")
    file = st.file_uploader("C", label_visibility='collapsed')
    if file is not None:
        queries = load_queries_from_file(file)
        handle_queries(queries, config, bool_queries=True)
    # if st.button("Generate Boolean Query File"):
    


if __name__ == "__main__":
    print("This is TP1")
    
    st.set_page_config(
        page_title="My App",
        page_icon="🌟",
        layout="wide",  # options: "centered" or "wide"
    )
    
    main(st)