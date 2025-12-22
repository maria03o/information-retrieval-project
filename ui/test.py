import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt



def main():
    data = {
        "query": [1, 2, 3, 4, 5, 6],
        "score": [1.4, 0.5, 3.6, 4.0, 2.2, 5.1],
    }
    df = pd.DataFrame(data).set_index("query")
    st.line_chart(df)
    # x = df["query"]
    # y = df["score"]   # replace with your metric column

    # fig, ax = plt.subplots()
    # ax.plot(x, y, marker="o")

    # ax.set_xlabel("Query ID")
    # ax.set_ylabel("Score")
    # ax.set_title("Metric per Query")

    # st.pyplot(fig)
    
if __name__ == "__main__":
    main()