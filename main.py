import os
import re
import warnings
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from crewai import Agent, Crew, Process, Task
from crewai_tools import SerperDevTool
from langchain_openai import ChatOpenAI

from sheets.sheets_service import log_and_fetch_latest_query
from knowledge.kg_sources import kg_rule_source, pdf_policy_source
from gmail.email_service import send_customer_email
from knowledge.retriever_tool import search_policy_vector_db
from knowledge.memory_service import fetch_customer_history, save_conversation_turn
from router import classify_query_path, execute_fast_path_response

# Suppress unnecessary logs and deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)
os.environ["OTEL_SDK_DISABLED"] = "true"
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

load_dotenv()

TARGET_RECIPIENT_EMAIL = os.getenv("SENDER_EMAIL")

# ------------------------------------------------------------------
# 1. Pydantic Output Schemas
# ------------------------------------------------------------------
class SentimentOutput(BaseModel):
    sentiment: str = Field(..., description="Sentiment: Positive, Neutral, Frustrated, or Angry")
    urgency: str = Field(..., description="Urgency level: Low, Medium, High, or Critical")
    should_escalate: bool = Field(..., description="True if customer is angry, frustrated, or threatening legal action")
    reason: str = Field(..., description="Brief explanation for sentiment classification")

class ValidationOutput(BaseModel):
    query: str = Field(..., description="Original customer query")
    answer: str = Field(..., description="Verified factual answer")
    confidence_score: float = Field(..., description="Confidence score between 0 and 100")
    source_used: str = Field(..., description="Primary source used")

class ComplianceOutput(BaseModel):
    approved: bool = Field(..., description="True if email meets compliance guidelines")
    pii_detected: bool = Field(..., description="True if sensitive PII like card numbers was detected")
    unauthorized_commitment: bool = Field(..., description="True if unauthorized financial or legal guarantees are present")
    sanitized_email_body: str = Field(..., description="Polished email with PII redacted")
from langchain_openai import ChatOpenAI

def check_escalation_needed(user_query: str) -> bool:
    """Evaluates sentiment to detect frustrated or legal-threat queries."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"""
    Analyze if this customer email requires human escalation due to high frustration, legal threats, or RBI complaints.
    
    Email: "{user_query}"
    
    Respond ONLY with "ESCALATE" or "SAFE".
    """
    res = llm.invoke(prompt).content.strip().upper()
    return "ESCALATE" in res
# ------------------------------------------------------------------
# 2. Guardrail & Security Helpers
# ------------------------------------------------------------------
def sanitize_input_query(user_query: str) -> str:
    """Detects and blocks prompt injection attacks before processing."""
    forbidden_patterns = [
        r"ignore\s+(all\s+)?previous\s+instructions",
        r"system\s+prompt",
        r"you\s+are\s+now\s+a",
        r"act\s+as\s+a",
        r"disregard\s+above"
    ]
    for pattern in forbidden_patterns:
        if re.search(pattern, user_query, re.IGNORECASE):
            raise ValueError("[Guardrail Triggered] Potential Prompt Injection attack detected.")
    return user_query

def sanitize_pii(text: str) -> str:
    """Programmatic fallback to mask 16-digit credit card numbers."""
    card_pattern = r'\b(?:\d[ -]*?){13,16}\b'
    return re.sub(card_pattern, "[REDACTED_CARD_NUMBER]", text)

def verify_fact_grounding(retrieved_facts: str, generated_email: str) -> bool:
    """Audits draft email against ChromaDB facts to detect hallucinations."""
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"""
    Compare the GENERATED EMAIL against the RETRIEVED POLICY FACTS.
    
    RETRIEVED FACTS:
    {retrieved_facts}
    
    GENERATED EMAIL:
    {generated_email}
    
    Does the email contain any numerical values, fee figures, or policy claims NOT in retrieved facts?
    Respond strictly with "FAIL" if hallucinations exist, or "PASS" if factual.
    """
    response = llm.invoke(prompt).content.strip().upper()
    return "PASS" in response

# ------------------------------------------------------------------
# 3. Agent Definitions
# ------------------------------------------------------------------
web_search_tool = SerperDevTool()

sentiment_agent = Agent(
    role="Customer Sentiment & Urgency Classifier",
    goal="Analyze customer tone and identify high-risk queries requiring escalation.",
    backstory="Empathetic customer relations specialist for HDFC Bank evaluating customer emails for frustration and legal risks.",
    memory=True,
    verbose=True
)

policy_rag_agent = Agent(
    role="HDFC Policy Research Specialist",
    goal="Extract accurate policy guidelines for query: '{user_query}' considering conversation history: '{conversation_history}'",
    backstory="Specialized AI policy researcher retrieving precise HDFC Bank rules from persistent vector memory.",
    tools=[search_policy_vector_db],
    memory=True,
    verbose=True
)

validation_agent = Agent(
    role="Policy Compliance Auditor",
    goal="Verify answer quality against policy standards.",
    backstory="Auditor ensuring factual accuracy and score assignment.",
    tools=[web_search_tool],
    memory=True,
    verbose=True
)

email_writer_agent = Agent(
    role="Customer Communications Representative",
    goal="Format policy facts into a courteous, empathetic customer response.",
    backstory="Professional customer service writer drafting empathetic emails.",
    memory=True,
    verbose=True
)

compliance_guardrail_agent = Agent(
    role="Brand & Privacy Protection Specialist",
    goal="Sanitize PII and ensure response compliance without unauthorized financial commitments.",
    backstory="Security auditor redacting private identifiers and preventing unapproved legal promises.",
    memory=True,
    verbose=True
)

# ------------------------------------------------------------------
# 4. Pipeline Execution Routine
# ------------------------------------------------------------------
def run_email_agentic_system(sender: str, subject: str, query_text: str):
    print("\n==================================================")
    print("STEP 1: Guardrails, Memory Fetching & Sheet Logging")
    print("==================================================")
    
    # 1. Input Guardrail
    try:
        query_text = sanitize_input_query(query_text)
    except ValueError as e:
        print(f"\n[ALERT - SECURITY GUARDRAIL TRIGGERED]: {e}")
        return None

    # 2. Sheet Logging & Customer Conversation History
    processed_query = log_and_fetch_latest_query(sender, subject, query_text)
    customer_history = fetch_customer_history(sender)
    
    print(f"Customer Sender  : {sender}")
    print(f"Retrieved Query  : '{processed_query}'")
    print(f"Multi-Turn Context: {'Available' if customer_history != 'No prior conversation history found.' else 'None'}")

    # 3. Query Path Routing Optimization
    print("\n==================================================")
    print("STEP 2: Fast-Path / Slow-Path Query Routing")
    print("==================================================")
    path = classify_query_path(processed_query)
    print(f"[Router Decision]: Path Selected -> {path}")

    if path == "FAST_PATH":
        print("\n[Fast-Path Routing] Resolving query directly using lightweight LLM...")
        draft_email = execute_fast_path_response(processed_query, customer_history)
        final_email_body = sanitize_pii(draft_email)
    else:
        print("\n[Slow-Path Routing] Triggering full 5-agent CrewAI pipeline...")
        
        # Define Tasks dynamically with context inputs
        task_sentiment = Task(
            description=f"Analyze tone for query: '{processed_query}'. History: '{customer_history}'. Assign sentiment, urgency, and should_escalate.",
            expected_output="Sentiment analysis adhering strictly to SentimentOutput schema.",
            output_pydantic=SentimentOutput,
            agent=sentiment_agent
        )

        task_rag = Task(
            description=f"Search HDFC policy guidelines for query: '{processed_query}' and history: '{customer_history}' using vector search.",
            expected_output="Structured policy facts.",
            agent=policy_rag_agent
        )

        task_validation = Task(
            description="Validate policy facts and assign confidence score.",
            expected_output="Validated answer adhering to ValidationOutput schema.",
            output_pydantic=ValidationOutput,
            agent=validation_agent
        )

        task_email_draft = Task(
            description="Draft professional email response based on validated policy facts.",
            expected_output="Complete structured email body.",
            agent=email_writer_agent
        )

        task_compliance = Task(
            description="Review email, redact PII, and ensure no unauthorized promises exist.",
            expected_output="Sanitized output adhering to ComplianceOutput schema.",
            output_pydantic=ComplianceOutput,
            agent=compliance_guardrail_agent
        )

        email_crew = Crew(
            agents=[
                sentiment_agent,
                policy_rag_agent,
                validation_agent,
                email_writer_agent,
                compliance_guardrail_agent
            ],
            tasks=[
                task_sentiment,
                task_rag,
                task_validation,
                task_email_draft,
                task_compliance
            ],
            process=Process.sequential,
            knowledge_sources=[kg_rule_source, pdf_policy_source],
            memory=True,
            verbose=True
        )

        crew_output = email_crew.kickoff(inputs={
            "user_query": processed_query,
            "conversation_history": customer_history
        })

        sentiment_result = task_sentiment.output.pydantic
        compliance_result = task_compliance.output.pydantic
        rag_facts = task_rag.output.raw

        # Escalation Guardrail
        if sentiment_result and sentiment_result.should_escalate:
            print("\n" + "!"*60)
            print("ALERT: HIGH-RISK / FRUSTRATED QUERY ESCALATED TO HUMAN SUPPORT")
            print("!"*60)
            print(f"Reason: {sentiment_result.reason}")
            return None

        final_email_body = compliance_result.sanitized_email_body if compliance_result else crew_output.raw
        final_email_body = sanitize_pii(final_email_body)

        # Hallucination Guardrail Check
        print("\n[GUARDRAIL] Verifying Fact Grounding against ChromaDB...")
        if not verify_fact_grounding(rag_facts, final_email_body):
            print("\n[ALERT - GUARDRAIL TRIGGERED]: Hallucination detected in draft. Pipeline aborted.")
            return None

    # Review & Interactive Dispatch
    print("\n" + "="*60)
    print("AUDIT & REVIEW DASHBOARD")
    print("="*60)
    print(f"Customer Sender : {sender}")
    print(f"Original Subject: {subject}")
    print(f"Routing Path    : {path}")
    print("-" * 60)
    print("PROPOSED EMAIL DRAFT:")
    print("-" * 60)
    print(final_email_body)
    print("="*60)

    print(f"\n[HUMAN APPROVAL REQUIRED]")
    print(f"Target Recipient (.env): {TARGET_RECIPIENT_EMAIL}")
    
    user_approval = input("Do you approve sending this email? (yes/no): ")
    
    if user_approval.strip().lower() in ["yes", "y"]:
        print("\n==================================================")
        print("STEP 3: Dispatching Email & Updating Memory DB")
        print("==================================================")
        send_customer_email(TARGET_RECIPIENT_EMAIL, f"Re: {subject}", final_email_body)
        
        # Save turn to SQLite Multi-Turn Memory
        save_conversation_turn(sender, processed_query, final_email_body)
        
        print(f"[Success] Email sent to {TARGET_RECIPIENT_EMAIL} and saved to multi-turn memory.")
        return final_email_body
    else:
        print("\n[Pipeline Aborted] Email dispatch rejected by operator.")
        return None

if __name__ == "__main__":
    test_sender = "customer@example.com"
    test_subject = "HDFC Credit Card Terms"
    test_query = "What is the interest rate for Infinia cards, and what penalty does the bank pay if card closure is delayed?"

    run_email_agentic_system(test_sender, test_subject, test_query)