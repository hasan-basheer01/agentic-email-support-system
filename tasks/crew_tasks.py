from crewai import Task
from pydantic import BaseModel, Field
from agents.crew_agents import policy_rag_agent, validation_agent, email_response_agent

class ValidationSchema(BaseModel):
    final_answer: str = Field(..., description="The verified answer text")
    confidence_score: float = Field(..., description="Score between 0 and 100")
    source_used: str = Field(..., description="RAG or Serper Search")
    requires_human_approval: bool = Field(..., description="True if score < 60")

rag_task = Task(
    description="Search PDF and Knowledge Graph for: '{user_query}'. Formulate an answer and return context.",
    expected_output="An initial draft answer along with retrieved source text.",
    agent=policy_rag_agent
)

validation_task = Task(
    description=(
        "1. Evaluate the draft answer using the Calculate Confidence Score tool.\n"
        "2. IF score < 80: Execute SerperDevTool web search, update the answer, and re-score.\n"
        "3. IF score < 60: Set requires_human_approval to True.\n"
        "4. Return strict JSON according to ValidationSchema."
    ),
    expected_output="A validated answer schema containing confidence score and sources.",
    output_pydantic=ValidationSchema,
    agent=validation_agent
)

email_task = Task(
    description="Format the validated output into a structured email reply with a greeting, bullet points, and sign-off.",
    expected_output="A complete email response ready to send.",
    agent=email_response_agent
)