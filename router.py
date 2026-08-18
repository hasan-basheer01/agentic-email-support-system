import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import re

# Load environment variables from .env file
load_dotenv()
def classify_query_path(user_query: str) -> str:
    """
    Classifies queries as FAST_PATH (simple contact/general questions) 
    or SLOW_PATH (complex policy inquiries requiring RAG & multi-agent audit).
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"""
    Analyze the customer query:
    "{user_query}"
    
    Determine if this is a:
    1. FAST_PATH: Simple, generic inquiry (e.g., customer service number, branch hours, email contacts, greeting).
    2. SLOW_PATH: Complex policy inquiry requiring document lookup, fee/penalty calculations, terms, or disputes.
    
    Respond strictly with "FAST_PATH" or "SLOW_PATH".
    """
    response = llm.invoke(prompt).content.strip().upper()
    return "FAST_PATH" if "FAST" in response else "SLOW_PATH"

def execute_fast_path_response(user_query: str, history: str) -> str:
    """Generates a direct, lightweight email response for fast-path queries in under 2 seconds."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
    prompt = f"""
    You are an empathetic customer service representative for HDFC Bank.
    
    CONVERSATION HISTORY:
    {history}
    
    CUSTOMER QUERY:
    {user_query}
    
    Draft a concise, courteous email response addressing the customer's request directly.
    Include a clear subject line, polite greeting, direct answer, and professional sign-off.
    """
    return llm.invoke(prompt).content.strip()



def redact_pii(text: str) -> str:
    """Scrubs 16-digit credit card sequences from input strings."""
    card_pattern = r"\b(?:\d[ -]*?){13,16}\b"
    return re.sub(card_pattern, "[REDACTED_CARD_NUMBER]", text)