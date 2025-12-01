import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# -----------------------------
# 1. Load and Preprocess Documents
# -----------------------------
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

print("📂 Loading document...")
loader = PyPDFLoader("data/contract.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150,
    separators=["\n\n", "\n", ".", " ", ""]
)
chunks = splitter.split_documents(docs)

# -----------------------------
# 2. Embeddings + FAISS Vector Store
# -----------------------------
from langchain_openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS

print("⚡ Creating embeddings and FAISS index...")
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
vectorstore = FAISS.from_documents(chunks, embeddings)

# -----------------------------
# 3. Build RetrievalQA
# -----------------------------
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, openai_api_key=OPENAI_API_KEY)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
    chain_type="stuff"
)

# -----------------------------
# 4. Interactive Terminal Chatbot
# -----------------------------
print("\n🤖 Document Q&A Chatbot is ready! (type 'exit' to quit)\n")

while True:
    query = input("You: ")
    if query.lower() in ["exit", "quit", "q"]:
        print("👋 Goodbye!")
        break

    try:
        response = qa_chain.run(query)
        print("Bot:", response, "\n")
    except Exception as e:
        print("❌ Error:", e)
