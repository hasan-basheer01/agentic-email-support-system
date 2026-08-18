import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
PDF_PATH = os.path.join(BASE_DIR, "credit-card-policy.pdf")

def initialize_vector_store():
    """Ingests PDF documentation into persistent ChromaDB storage."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    # Return existing vector store if already initialized
    if os.path.exists(CHROMA_PATH) and os.listdir(CHROMA_PATH):
        print(f"[ChromaDB] Loading existing vector database from {CHROMA_PATH}...")
        return Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"Source document missing at {PDF_PATH}")

    print(f"[ChromaDB] Ingesting {PDF_PATH}...")
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()

    # Split documents into optimal chunks for retrieval
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100
    )
    chunks = text_splitter.split_documents(docs)

    print(f"[ChromaDB] Indexing {len(chunks)} text chunks into Chroma vector store...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"[ChromaDB] Vector database successfully saved to {CHROMA_PATH}.")
    return vector_store

if __name__ == "__main__":
    # Suppress non-critical deprecation warnings during ingestion
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    initialize_vector_store()