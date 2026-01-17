import os
from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
from langgraph.graph import StateGraph, END
from groq import Groq
import logging
from app.core.config import settings
from app.core.vector_store import SentinelVectorStore

logger = logging.getLogger(__name__)

# Initialize Groq Client
client = Groq(api_key=settings.GROQ_API_KEY)
# Initialize Vector Store
vector_store = SentinelVectorStore()

class InterviewState(TypedDict):
    messages: Annotated[List[Dict[str, Any]], "Chat history"]
    current_topic: str
    context_docs: List[Dict[str, Any]]
    feedback: str # Internal feedback string
    next_action: str # continue, dig_deeper, wrap_up
    question_count: int
    scores: List[Dict[str, Any]] # List of {depth, clarity, originality, ...}

def retrieve_context(state: InterviewState):
    """
    Node: Retrieve context for the current topic.
    """
    topic = state.get("current_topic", "General Introduction")
    logger.info(f"--- Retrieving Context for: {topic} ---")
    
    docs = vector_store.query_context(topic, n_results=3)
    
    # If no docs found, maybe fallback or just proceed with empty
    return {"context_docs": docs}

def generate_question(state: InterviewState):
    """
    Node: Generate a question based on context and history.
    """
    logger.info("--- Generating Question ---")
    topic = state.get("current_topic")
    docs = state.get("context_docs", [])
    history = state.get("messages", [])
    
    # Format context
    context_text = "\n".join([f"- {d['text']}" for d in docs]) if docs else "No specific context available."
    
    # Recent history (limit context window)
    recent_history = history[-4:] # Last 2 turns
    
    system_prompt = f"""You are Sentinel, an advanced AI technical interviewer.
    Your goal is to interview the candidate about the topic: "{topic}".
    Use the following retrieved context (which represents what the candidate just presented or knows) to ask a relevant, challenging technical question.
    Context: {context_text}

    Rules:
    1. Be professional but direct.
    2. If the context contains code, ask about edge cases or optimizations.
    3. If the context is empty, ask a general foundational question about {topic}.
    4. Do not repeat questions.
    """
    
    # Construct messages for LLM
    llm_messages = [{"role": "system", "content": system_prompt}]
    llm_messages.extend(recent_history)
    
    response = ""
    try:
        if not settings.GROQ_API_KEY:
             raise Exception("No API Key")
             
        completion = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=llm_messages,
            temperature=0.7,
            max_tokens=250
        )
        response = completion.choices[0].message.content
    except Exception as e:
        response = f"[MOCK] This is a simulated question about {topic} because the LLM is unreachable ({e})."
        logger.error(f"LLM Error: {e}")

    # Append to history
    # Increment question count
    count = state.get("question_count", 0) + 1
    return {"messages": [dict(role="assistant", content=response)], "question_count": count}

def evaluate_answer(state: InterviewState):
    """
    Node: Evaluate the user's latest answer.
    """
    logger.info("--- Evaluating Answer ---")
    history = state.get("messages", [])
    if not history or history[-1]["role"] != "user":
        return {"feedback": "No answer provided.", "scores": []}
    
    last_user_msg = history[-1]["content"]
    last_agent_msg = history[-2]["content"] if len(history) > 1 else "Start of interview"
    docs = state.get("context_docs", [])
    context_text = "\n".join([f"- {d['text']}" for d in docs])
    
    system_prompt = f"""You are an Expert Technical Interviewer Evaluator.
    Question Asked: {last_agent_msg}
    Context Available: {context_text}
    Candidate Answer: {last_user_msg}

    Task:
    Evaluate the candidate's answer based on the following RUBRIC:
    1. **Technical Depth**: Does the answer cover underlying mechanisms and edge cases?
    2. **Clarity of Explanation**: Is the explanation easy to follow and precise?
    3. **Originality**: Does the candidate provide unique insights or just textbook definitions?
    4. **Understanding of Implementation**: Does the answer demonstrate practical coding implementation knowledge?

    Output Format:
    Score each category (1-10).
    Provide a brief qualitative feedback summary.
    Suggest 'dig_deeper', 'next_topic', or 'end_interview'.

    Format string:
    Technical Depth: <score>/10
    Clarity: <score>/10
    Originality: <score>/10
    Implementation: <score>/10
    Feedback: <text>
    Action: <action>
    """

    try:
        if not settings.GROQ_API_KEY:
             raise Exception("No API Key")

        completion = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[{"role": "system", "content": system_prompt}],
            temperature=0.1
        )
        evaluation = completion.choices[0].message.content
        
        # Parse logic is brittle, we rely on the structured output
        # For now, just store the raw evaluation as "feedback" for routing
        # and maybe try to parse a rough score?
        # Ideally, we would ask LLM for JSON.
        
        new_score = {"raw_eval": evaluation, "turn": state.get("question_count", 0)}
        existing_scores = state.get("scores", [])
        existing_scores.append(new_score)
        return {"feedback": evaluation, "scores": existing_scores}
        
    except Exception as e:
        logger.error(f"LLM Error: {e}")
        return {"feedback": "Error evaluating", "scores": []}

def router_logic(state: InterviewState):
    """
    Node: Router Logic (Logic to decide next step).
    """
    logger.info("--- Routing ---")
    
    # Check if we hit the limit
    if state.get("question_count", 0) >= 5:
        return "final_feedback"

    feedback = state.get("feedback", "").lower()
    
    # Parse Action from feedback string
    next_action = "continue"
    if "action: dig_deeper" in feedback:
        next_action = "dig_deeper"
    elif "action: end_interview" in feedback or "action: end" in feedback:
        next_action = "final_feedback" # Changed from "end" to "final_feedback"
    
    return {"next_action": next_action}

def generate_final_feedback(state: InterviewState):
    """
    Generate a final report based on accumulated scores/evaluations.
    """
    logger.info("--- Generating Final Report ---")
    scores = state.get("scores", [])
    
    # Simple aggregation (or call LLM)
    report = "### Final Interview Feedback ###\n\n"
    for i, s in enumerate(scores):
        report += f"**Question {i+1}**: {s.get('raw_eval', '')[:100]}...\n"
        
    # TODO: Could send all `scores` to LLM for a summary.
    return {"messages": [dict(role="assistant", content=report)]}

# workflow definition
workflow = StateGraph(InterviewState)

# Add Nodes
workflow.add_node("retrieve_context", retrieve_context)
workflow.add_node("generate_question", generate_question)
workflow.add_node("evaluate_answer", evaluate_answer)
workflow.add_node("router_logic", router_logic)
workflow.add_node("final_feedback", generate_final_feedback)

def route_start(state: InterviewState):
    messages = state.get("messages", [])
    if messages and messages[-1]["role"] == "user":
        return "evaluate_answer"
    return "retrieve_context"

# Set Conditional Entry Point
workflow.set_conditional_entry_point(
    route_start,
    {
        "evaluate_answer": "evaluate_answer",
        "retrieve_context": "retrieve_context"
    }
)

# Add Edges
workflow.add_edge("retrieve_context", "generate_question")
workflow.add_edge("generate_question", END)
workflow.add_edge("evaluate_answer", "router_logic")

workflow.add_conditional_edges(
    "router_logic",
    lambda state: "final_feedback" if state.get("question_count", 0) >= 5 else 
                  state.get("next_action", "continue"),
    {
        "continue": "retrieve_context", # New context check
        "dig_deeper": "generate_question", # Ask follow up (skip retrieve)
        "wrap_up": "final_feedback",
        "final_feedback": "final_feedback"
    }
)

workflow.add_edge("final_feedback", END)

app = workflow.compile()
