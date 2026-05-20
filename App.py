
import streamlit as st
import pandas as pd
import os
from langchain_groq.chat_models import ChatGroq
from langchain_experimental.agents.agent_toolkits.pandas.base import create_pandas_dataframe_agent

st.title("Product Data Agent with Groq and Streamlit")

st.markdown(
    "This application uses a LangChain agent with a Groq LLM to query a pandas DataFrame. "
    "It requires a `GROQ_API_KEY` to be set as an environment variable in Colab for testing, "
    "or in Streamlit's secrets for deployment."
)

# --- Load API Key from Environment Variable (for Colab) or Streamlit Secrets (for Deployment) ---
# For Colab: Ensure you've set os.environ['GROQ_API_KEY'] = 'your_groq_api_key' in a previous cell.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.warning("GROQ_API_KEY not found. Please set it as an environment variable or in Streamlit secrets.")
    st.stop()

# --- Load Data ---
# Ensure products-1000.csv is in the same directory as App.py for deployment
try:
    df = pd.read_csv("products-1000.csv")
except FileNotFoundError:
    st.error("Error: 'products-1000.csv' not found. Please ensure it's in the same directory as App.py.")
    st.stop()

# --- Initialize LLM and Agent --- (Ensure these libraries are installed)
llm = ChatGroq(model_name="llama-3.1-8b-instant", api_key=GROQ_API_KEY)
agent = create_pandas_dataframe_agent(
    llm,
    df,
    verbose=True,
    allow_dangerous_code=True
)

# --- Streamlit UI for User Query ---
user_query = st.text_input("Enter your query about the product data:", "Show products in the Skincare Category?")

if st.button("Run Query"):
    if user_query:
        with st.spinner("Running agent..."):
            try:
                response = agent.invoke(user_query)
                st.write("### Agent Response:")
                st.write(response['output'])
            except Exception as e:
                st.error(f"An error occurred: {e}")
    else:
        st.warning("Please enter a query.")
