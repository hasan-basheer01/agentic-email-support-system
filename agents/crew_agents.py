from crewai import Agent
from crewai_tools import PDFSearchTool
from tools.search_tool import web_search_tool
from tools.confidence_tool import confidence_evaluator_tool

pdf_search_tool = PDFSearchTool(pdf="knowledge/credit-card-policy.pdf")

# Agent 1: RAG Specialist
policy_rag_agent = Agent(
    role="Policy Research Specialist",
    goal="Retrieve precise facts from the HDFC Credit Card PDF and Knowledge Graph for query: {user_query}",
    backstory="You are an expert AI retrieval system capable of parsing complex financial policies.",
    tools=[pdf_search_tool],
    memory=True,
    verbose=True
)

# Agent 2: Validation & Compliance Auditor
validation_agent = Agent(
    role="Policy Answer Auditor",
    goal="Verify answer accuracy. If confidence score < 80, run web search fallback to improve the answer.",
    backstory="You are a strict compliance reviewer. You guarantee facts meet an 80%+ accuracy threshold.",
    tools=[confidence_evaluator_tool, web_search_tool],
    human_input=False, # Dynamic HITL triggered on low score in main loop
    memory=True,
    verbose=True
)

# Agent 3: Response Specialist
email_response_agent = Agent(
    role="Customer Communications Specialist",
    goal="Draft an empathetic, professional email based on validated policy facts.",
    backstory="You format verified knowledge into polite, structured corporate communications.",
    memory=True,
    verbose=True
)