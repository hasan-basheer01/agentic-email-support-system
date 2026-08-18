import os
from crewai.tools import tool
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")

@tool("Search HDFC Bank Policy Database")
def search_policy_vector_db(query: str) -> str:
    """
    Searches the persistent HDFC policy vector database for information 
    matching the query. Use this tool to find credit card terms, fees, interest rates, 
    and closure rules.
    """
    if not os.path.exists(CHROMA_PATH):
        return "Error: Policy database not initialized. Please run vector_store.py first."

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    # Search top 4 most relevant chunks
    results = vector_store.similarity_search(query, k=4)

    if not results:
        return "No relevant policy documents found matching the inquiry."

    retrieved_text = "\n\n---\n\n".join([f"Excerpt {i+1}:\n" + doc.page_content for i, doc in enumerate(results)])
    return retrieved_text