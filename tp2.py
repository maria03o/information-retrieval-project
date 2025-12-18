
import math
from collections import defaultdict, deque
import streamlit as st
import util
import pandas as pd
import numpy as np


def parse_bool_query(tokens):
    # Shunting-yard like parser to AST with operators AND (prec 2), OR (prec 1), NOT (prec 3, unary)
    tokens = deque(tokens)

    def parse_expression(min_prec=0):
        left = parse_factor()
        while tokens and tokens[0] in ("AND", "OR"):
            op = tokens[0]
            prec = 2 if op == "AND" else 1
            if prec < min_prec:
                break
            tokens.popleft()
            right = parse_expression(prec + 1)
            left = (op, left, right)
        return left

    def parse_factor():
        if not tokens:
            return None
        tok = tokens.popleft()
        if tok == "(":
            node = parse_expression()
            if tokens and tokens[0] == ")":
                tokens.popleft()
            return node
        elif tok == "NOT":
            child = parse_factor()
            return ("NOT", child)
        else:
            return ("TERM", tok)

    ast = parse_expression()
    return ast




# ==================================
# ========== TO REVIEW =============
# ==================================

# -------------------------
# Evaluation Classic Boolean
# -------------------------
def eval_classic_bool(ast, direct_index):
    # retourne l'ensemble des documents (IDs) qui satisfont l'ast
    # helper to evaluate AST into set of docs
    all_docs = set(direct_index.keys())
    print(f"\n===== DEBUG: eval_classic_bool, ast {ast} ======\n")
    def eval_node(node):
        if node is None:
            return set()
        typ = node[0]
        if typ == "TERM":
            t = node[1]
            docs_with = set()
            for doc, terms in direct_index.items():
                if t in terms:
                    docs_with.add(doc)
            print(f"DEBUG: TERM '{t}' found in docs: {docs_with}")
            return docs_with
        elif typ == "AND":
            l = eval_node(node[1])
            r = eval_node(node[2])
            print(f"DEBUG: eval AND for node1={node[1]}, node2={node[2]}, intersection={l & r}")
            return l & r
        elif typ == "OR":
            l = eval_node(node[1])
            r = eval_node(node[2])
            print(f"DEBUG: eval OR for node1={node[1]}, node2={node[2]}, union={l | r}")
            return l | r
        elif typ == "NOT":
            child = eval_node(node[1])
            print(f"DEBUG: eval NOT for node={node[1]}, complement={all_docs - child}")
            return all_docs - child
        else:
            return set()
    return eval_node(ast)

# -------------------------
# Evaluation Fuzzy Boolean (min/max/1-w)
# On retourne pour chaque doc un score dans [0,1]
# -------------------------
def eval_fuzzy_bool(ast, direct_index):
    # normalized_weights: doc -> term -> weight in [0,1]
    def term_score(doc, term):
        if term in direct_index[doc]:
            return direct_index[doc][term].weight
        return 0.0
    print(f"\n==== DEBUG: eval_fuzzy_bool, ast {ast}====\n")
    def eval_node(node, doc):
        typ = node[0]
        if typ == "TERM":
            score = term_score(doc, node[1])
            print(f"DEBUG: term_score for doc={doc}, term={node[1]} = {score}")
            return term_score(doc, node[1])
        if typ == "AND":
            a = eval_node(node[1], doc)
            b = eval_node(node[2], doc)
            print(f"DEBUG: eval AND for doc={doc}, node1={node[1]}, node2={node[2]}, min={min(a,b)}")
            return min(a, b)
        if typ == "OR":
            a = eval_node(node[1], doc)
            b = eval_node(node[2], doc)
            print(f"DEBUG: eval OR for doc={doc}, node1={node[1]}, node2={node[2]}, max={max(a,b)}")
            return max(a, b)
        if typ == "NOT":
            a = eval_node(node[1], doc)
            print(f"DEBUG: eval NOT for doc={doc}, node={node[1]}, 1 - {a} = {1.0 - a}")
            return 1.0 - a
        return 0.0
    scores = {}
    for doc in direct_index:
        print(f"--- Evaluating doc {doc} ---")
        scores[doc] = eval_node(ast, doc)
    return scores

# -------------------------
# Extended Boolean (p-norm)
# Formules (p ≥ 1):
# AND: degree = 1 - ( (sum (1 - wi)^p) / n )^(1/p)
# OR: degree = ( (sum wi^p) / n )^(1/p)
# NOT: 1 - w
# Si un terme absent -> wi = 0
# -------------------------
def eval_extended_bool(ast, normalized_weights, direct_index, p=2.0):
    docs = list(direct_index.keys())
    def term_w(doc, term):
        return normalized_weights.get(doc, {}).get(term, 0.0)
    def flatten_terms(node):
        # retourne la liste des termes si le node est un OR/AND en aplatissant
        typ = node[0]
        if typ == "TERM":
            return [node]
        if typ in ("AND","OR"):
            left = flatten_terms(node[1])
            right = flatten_terms(node[2])
            return left + right
        return [node]
    def eval_node(node, doc):
        typ = node[0]
        if typ == "TERM":
            return term_w(doc, node[1])
        if typ == "NOT":
            return 1.0 - eval_node(node[1], doc)
        if typ == "AND":
            terms = flatten_terms(node)
            n = len(terms)
            if n == 0: return 0.0
            s = 0.0
            for tnode in terms:
                w = eval_node(tnode, doc)
                s += (1.0 - w) ** p
            val = 1.0 - ( (s / n) ** (1.0 / p) )
            return max(0.0, min(1.0, val))
        if typ == "OR":
            terms = flatten_terms(node)
            n = len(terms)
            if n == 0: return 0.0
            s = 0.0
            for tnode in terms:
                w = eval_node(tnode, doc)
                s += (w ** p)
            val = ( (s / n) ** (1.0 / p) )
            return max(0.0, min(1.0, val))
        return 0.0
    scores = {}
    for doc in docs:
        scores[doc] = eval_node(ast, doc)
    return scores

# ==================================
# ==================================
# ==================================





def inner(vector1, vector2):
    return np.dot(vector1, vector2)
def dice(vector1, vector2):
    numerator = 2 * np.dot(vector1, vector2)
    denominator = np.sum(vector1 ** 2) + np.sum(vector2 ** 2)
    if denominator == 0:
        return 0.0
    return numerator / denominator
def cosine(vector1, vector2):
    numerator = np.dot(vector1, vector2)
    denominator = np.sqrt(np.sum(vector1 ** 2) * np.sum(vector2 ** 2))
    if denominator == 0:
        return 0.0
    return numerator / denominator
def jaccard(vector1, vector2):
    numerator = np.dot(vector1, vector2)
    denominator = np.sum(vector1 ** 2) + np.sum(vector2 ** 2) - numerator
    if denominator == 0:
        return 0.0
    return numerator / denominator 


def main(st, direct_index, inverted_index, queries, bool_queries):
  
    st.title("Boolean and Vector Space Model")
    classic_bool_tab, fuzzy_bool_tab, extended_bool_tab, vsm_tab = st.tabs([
        "Classic Boolean", "Fuzzy Boolean", "Extended Boolean", "Vector Space Model"
    ])

    queries_ast = {name: parse_bool_query(terms) for name, terms in bool_queries.items()}

    with classic_bool_tab:
        # output : Q, D, bool
        results = []
        for name, terms in bool_queries.items():
            matching_docs = eval_classic_bool(queries_ast[name], direct_index)
            for doc_id in direct_index.keys():
                score = 1 if doc_id in matching_docs else 0
                results.append((name, doc_id, score))
        # st.subheader("Classic Boolean Results")
        df = util.convert_result_to_dataframe(results)
        st.dataframe(df)
        util.save_result("classic_boolean", df)

    with fuzzy_bool_tab:
        # output : Q, D, score
        results = []
        for name, terms in bool_queries.items():
            scores = eval_fuzzy_bool(queries_ast[name], direct_index)
            for doc_id, score in scores.items():
                results.append((name, doc_id, score))
        # st.subheader("Fuzzy Boolean Results")
        df = util.convert_result_to_dataframe(results)
        st.dataframe(df)
        util.save_result("fuzzy_boolean", df)

    with vsm_tab:
        # output : Q, D, score
        collection_terms = (sorted(inverted_index.keys()))
        inner_results = []
        dice_results = []
        cosine_results = []
        jaccard_results = []
        for name, terms in queries.items():
            query_vector = util.get_query_vector(collection_terms, terms)
            for doc_id, doc_terms in direct_index.items():
                doc_vector = util.get_doc_vector(collection_terms, doc_terms)
                inner_score = inner(query_vector, doc_vector)
                dice_score = dice(query_vector, doc_vector)
                cosine_score = cosine(query_vector, doc_vector)
                jaccard_score = jaccard(query_vector, doc_vector)
                inner_results.append((name, doc_id, inner_score))
                dice_results.append((name, doc_id, dice_score))
                cosine_results.append((name, doc_id, cosine_score))
                jaccard_results.append((name, doc_id, jaccard_score))
        
        inner_product_tab, dice_tab, cosine_tab, jaccard_tab = st.tabs([
            "Inner Product", "Dice", "Cosine", "Jaccard"
        ])

        with inner_product_tab:
            df = util.convert_result_to_dataframe(inner_results)
            st.dataframe(df)
            util.save_result("inner_product", df)

        with dice_tab:
            df = util.convert_result_to_dataframe(dice_results)
            st.dataframe(df)
            util.save_result("dice", df)

        with cosine_tab:
            df = util.convert_result_to_dataframe(cosine_results)
            st.dataframe(df)
            util.save_result("cosine", df)

        with jaccard_tab:
            df = util.convert_result_to_dataframe(jaccard_results)
            st.dataframe(df)
            util.save_result("jaccard", df)


if __name__ == "__main__":

    print("This is TP2")

    direct_index, inverted_index = util.load_index_files()
    queries = util.load_queries_file(util.queries_path)
    bool_queries = util.load_queries_file(util.bool_queries_path)

    st.set_page_config(
        page_title="TP2",
        page_icon="🌟",
        layout="wide", 
    )

    main(st, direct_index, inverted_index, queries, bool_queries)