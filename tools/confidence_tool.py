from crewai.tools import tool
from crewai_tools import SerperDevTool

@tool("Calculate Confidence Score")
def confidence_evaluator_tool(retrieved_context: str, generated_answer: str) -> float:
    """Evaluates the semantic coverage of the generated answer against context and returns a 0-100 score."""
    if not retrieved_context or len(retrieved_context.strip()) < 20:
        return 40.0
    
    context_words = set(retrieved_context.lower().split())
    answer_words = set(generated_answer.lower().split())
    
    overlap = context_words.intersection(answer_words)
    score = min(100.0, (len(overlap) / max(1, len(answer_words))) * 120.0)
    return round(score, 2)

web_search_tool = SerperDevTool()