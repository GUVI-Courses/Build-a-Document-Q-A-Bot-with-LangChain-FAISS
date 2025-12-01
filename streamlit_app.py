# ==========================================
# Streamlit Document Q&A Chatbot
# ==========================================

import os
from dotenv import load_dotenv
import streamlit as st

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# -----------------------------
# 1. LangChain Imports
# -----------------------------
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA


# -----------------------------
# 2. Streamlit Page Setup
# -----------------------------
st.set_page_config(page_title="📑 Document Q&A Chatbot", layout="wide")

# Custom dark theme styling
st.markdown("""
    <style>
        body {
            background-color: #0E1117;
            color: #FAFAFA;
        }
        .block-container {
            padding-top: 1rem;
            padding-bottom: 2rem;
            max-width: 900px;
            margin: auto;
        }
        .stTextInput input {
            background-color: #1E1E2F;
            color: #FAFAFA;
            border: 1px solid #444;
            border-radius: 10px;
        }
        .chat-bubble {
            padding: 15px;
            border-radius: 10px;
            margin-bottom: 10px;
        }
        .user-bubble {
            background-color: #2D2F3A;
            text-align: right;
        }
        .bot-bubble {
            background-color: #1E1E2F;
        }
    </style>
""", unsafe_allow_html=True)

st.title("🤖 Document Q&A Chatbot")
st.markdown("Ask questions about your PDF contract in a dark & stylish interface.")


# -----------------------------
# 3. File Upload + Preprocessing
# -----------------------------
uploaded_file = st.file_uploader("📂 Upload a PDF", type=["pdf"])

if uploaded_file:
    with open("uploaded_contract.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("✅ PDF uploaded successfully!")

    # Load & preprocess
    loader = PyPDFLoader("uploaded_contract.pdf")
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    chunks = splitter.split_documents(docs)

    # Embeddings + FAISS
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Build Retrieval QA
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=OPENAI_API_KEY)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type="stuff"
    )

    # -----------------------------
    # 4. Chat Interface
    # -----------------------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    query = st.text_input("💬 Ask a question about the contract:")

    if query:
        with st.spinner("🤔 Thinking..."):
            response = qa_chain.run(query)

        # Save chat history
        st.session_state.chat_history.append(("You", query))
        st.session_state.chat_history.append(("Bot", response))

    # Display chat history
    st.markdown("### Chat")
    for sender, message in st.session_state.chat_history:
        if sender == "You":
            st.markdown(f"<div class='chat-bubble user-bubble'>🙋 {message}</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='chat-bubble bot-bubble'>🤖 {message}</div>", unsafe_allow_html=True)
