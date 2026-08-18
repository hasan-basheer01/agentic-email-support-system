import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "customer_memory.db")

def init_memory_db():
    """Initializes the customer conversation history database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customer_conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sender_email TEXT NOT NULL,
            user_query TEXT NOT NULL,
            agent_response TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

def fetch_customer_history(sender_email: str, limit: int = 3) -> str:
    """Retrieves the last N conversation turns for context injection."""
    if not os.path.exists(DB_PATH):
        init_memory_db()
        return "No prior conversation history found."

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT user_query, agent_response 
        FROM customer_conversations 
        WHERE sender_email = ? 
        ORDER BY id DESC LIMIT ?
    """, (sender_email, limit))
    rows = cursor.fetchall()
    conn.close()

    if not rows:
        return "No prior conversation history found."

    history_str = []
    for q, a in reversed(rows):
        history_str.append(f"Customer: {q}\nAgent: {a}")
    return "\n---\n".join(history_str)

def save_conversation_turn(sender_email: str, user_query: str, agent_response: str):
    """Saves a completed query-response pair to memory."""
    init_memory_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO customer_conversations (sender_email, user_query, agent_response)
        VALUES (?, ?, ?)
    """, (sender_email, user_query, agent_response))
    conn.commit()
    conn.close()