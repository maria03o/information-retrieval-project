
import tp1, tp2, tp3, tp4, tp5, util
import streamlit as st

if __name__ == "__main__":
    direct_index, inverted_index = util.load_index_files()
    queries = util.load_queries_file(util.queries_path)
    bool_queries = util.load_queries_file(util.bool_queries_path)

    
    st.set_page_config(
        page_title="My App",
        page_icon="🌟",
        layout="wide",  # options: "centered" or "wide"
    )

    tp1_tab, tp2_tab, tp3_tab, tp4_tab, tp5_tab = st.tabs([
        "TP1 - Tokenization and Stemming",
        "TP2 - Boolean and Vector Space Model",
        "TP3 - Latent Semantic Indexing (LSI)",
        "TP4 - BIR Models",
        "TP5 - Language Models",
    ])

    with tp1_tab:
        tp1.main(st)
    with tp2_tab:
        tp2.main(st, direct_index, inverted_index, queries, bool_queries)
    with tp3_tab:
        tp3.main(st, direct_index, inverted_index, queries)
    with tp4_tab:
        tp4.main(st, direct_index, inverted_index, queries)
    with tp5_tab:
        tp5.main(st, direct_index, queries)
