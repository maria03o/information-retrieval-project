
import streamlit as st
import util
import pandas as pd



def mle(direct_index, query_terms):
    scores = {}
    for doc, terms in direct_index.items():
        score = 1.0
        total_terms = sum(term_data.frequency for term_data in terms.values())
        for term in query_terms:
            prob = 0
            if term in terms:
                term_freq = terms[term].frequency
                prob = term_freq / total_terms
            score *= prob
        scores[doc] = score
    return scores


def mle_add_one(direct_index, query_terms):
    scores = {}
    for doc, terms in direct_index.items():
        score = 1.0
        total_terms = sum(term_data.frequency for term_data in terms.values()) + len(terms)
        for term in query_terms:
            if term in terms:
                term_freq = terms[term].frequency
                prob = (term_freq + 1) / total_terms
            else:
                prob = 1 / total_terms
            score *= prob
        scores[doc] = score
    return scores


def good_turing(direct_index, query_terms):
    scores = {}
    for doc, terms in direct_index.items():
        total_terms = sum(term_data.frequency for term_data in terms.values())
        min_freq = min(term_data.frequency for term_data in terms.values())
        number_of_min_freq = sum(1 for term_data in terms.values() if term_data.frequency == min_freq)
        not_seen_weight = number_of_min_freq / total_terms
        seen_weight = 1 - not_seen_weight
        score = 1.0
        for term in query_terms:
            if term in terms:
                term_freq = terms[term].frequency
                prob = seen_weight * (term_freq / total_terms)
            else:
                prob = not_seen_weight
            score *= prob
        scores[doc] = score
    return scores


def jelinek_mercer(direct_index, query_terms, k):
    scores = {}
    global_term_frequencies = {}
    for terms in direct_index.values():
        for term, term_data in terms.items():
            global_term_frequencies[term] = global_term_frequencies.get(term, 0) + term_data.frequency
    total_global_terms = sum(global_term_frequencies.values())
    for doc, terms in direct_index.items():
        score = 1.0
        total_local_terms = sum(term_data.frequency for term_data in terms.values())
        for term in query_terms:
            local_term_freq = global_term_freq = 0
            if term in terms:
                local_term_freq = terms[term].frequency
            if term in global_term_frequencies:
                global_term_freq = (1 - k) * (global_term_frequencies[term] / total_global_terms)
            prob = k * (local_term_freq / total_local_terms) + (1 - k) * (global_term_freq / total_global_terms)
            score *= prob
        scores[doc] = score
    return scores


def dirichlet(direct_index, query_terms):
    average_document_size = sum((len(terms) for terms in direct_index.values())) / len(direct_index)
    scores = {}
    mu = 0.3 * average_document_size
    global_term_frequencies = {}
    for terms in direct_index.values():
        for term, term_data in terms.items():
            global_term_frequencies[term] = global_term_frequencies.get(term, 0) + term_data.frequency
    total_global_terms = sum(global_term_frequencies.values())
    for doc, terms in direct_index.items():
        score = 1.0
        total_local_terms = sum(term_data.frequency for term_data in terms.values())
        for term in query_terms:
            local_term_freq = global_term_prob = 0
            if term in terms:
                local_term_freq = terms[term].frequency
            if term in global_term_frequencies:
                global_term_prob = global_term_frequencies[term] / total_global_terms
            
            prob = (local_term_freq + mu * global_term_prob) / (total_local_terms + mu)
            score *= prob
        scores[doc] = score
    return scores



def main(st, direct_index, queries):

    st.title("Language Models")

    mle_tab, mle_add_one_tab, good_turing_tab, mercer_jinelek_tab, dirichlet_smoothing_tab = st.tabs([
        "Maximum Likelihood Estimation (MLE)",
        "MLE with Add-One Smoothing",
        "Good-Turing Smoothing",
        "Mercer-Jinelek Smoothing",
        "Dirichlet Smoothing",
    ])

    def run_simple_model(tab, model_func, model_name, file_name, *args):
        with tab:
            results = []
            for name, terms in queries.items():
                scores = model_func(direct_index, terms, *args)
                for doc, score in scores.items():
                    results.append((name, doc, score))
            st.subheader(model_name)
            df = util.convert_result_to_dataframe(results)
            st.dataframe(df)
        util.save_result(file_name, df)

    with mle_tab:
        run_simple_model(mle_tab, mle, "MLE", "mle")
    
    with mle_add_one_tab:
        run_simple_model(mle_add_one_tab, mle_add_one, "MLE with Add-One Smoothing", "mle_add_one")
    
    with good_turing_tab:
        run_simple_model(good_turing_tab, good_turing, "Good-Turing Smoothing", "good_turing")

    with mercer_jinelek_tab:
        st.markdown("**Smoothing Parameter k**")
        k = st.slider("Smoothing Parameter k", label_visibility="collapsed", min_value=0.0, max_value=1.0, value=0.5)
        run_simple_model(mercer_jinelek_tab, jelinek_mercer, "Jelinek Mercer", "jelinek_mercer", k)
    
    with dirichlet_smoothing_tab:
        run_simple_model(dirichlet_smoothing_tab, dirichlet, "Dirichlet", "dirichlet")


if __name__ == "__main__":
    print("This is TP5")

    direct_index, inverted_index = util.load_index_files()
    queries = util.load_queries_file(util.queries_path)

    st.set_page_config(
        page_title="TP5",
        page_icon="🌟",
        layout="wide",
    )

    main(st, direct_index, queries)