"""LangGraph orchestration with typed, allow-listed LangChain tools."""
import os
import time
import uuid
from typing import TypedDict
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
import engine
import warehouse
import vector_store
import model_provider

@tool
def analytics(name: str) -> dict:
    """Execute one allowed warehouse aggregate: revenue, regions, delivery, categories."""
    if name not in engine.QUERIES:
        raise ValueError("unknown analytics tool")
    return warehouse.query(name)

@tool
def knowledge(question: str) -> list:
    """Retrieve relevant review chunks from the persistent hybrid vector index."""
    return vector_store.search(question)

class State(TypedDict,total=False):
    question:str
    queue:list[str]
    completed:list[str]
    evidence:list[dict]
    errors:list[str]
    attempts:int
    trace:list[str]
    answer:list[str]

def planner(s):
    allowed=list(engine.QUERIES)+["reviews"]
    names=model_provider.select("Select tool identifiers only from "+str(allowed)+
          '. Return JSON {"tools":[]}. Question: '+s["question"],allowed) or engine.plan(s["question"])
    return {"queue":names[:5],"completed":[],"evidence":[],"errors":[],"attempts":0,"trace":["plan"]}

def run_tool(s):
    name=s["queue"][0]
    try:
        rows=knowledge.invoke({"question":s["question"]}) if name=="reviews" else [analytics.invoke({"name":name})]
        return {"queue":s["queue"][1:],"completed":s["completed"]+[name],
                "evidence":s["evidence"]+rows,"attempts":0,"trace":s["trace"]+[name]}
    except Exception as exc:
        if s["attempts"]==0:
            return {"attempts":1,"trace":s["trace"]+["retry:"+name]}
        return {"queue":s["queue"][1:],"attempts":0,"errors":s["errors"]+[name+":"+type(exc).__name__],
                "trace":s["trace"]+["failed:"+name]}

def route(s):
    return "tool" if s["queue"] else "answer"

def answer(s):
    lines=[]
    for e in s["evidence"]:
        if e["source"]=="query:revenue":
            rows=e["rows"]
            if len(rows)>1 and rows[-2]["revenue"]:
                change=100*(rows[-1]["revenue"]/rows[-2]["revenue"]-1)
                lines.append(f"Latest month revenue changed {change:+.1f}% [query:revenue].")
        elif e["source"].startswith("query:"):
            lines.append(f"Inspect the aggregates [{e['source']}].")
        else:
            lines.append(f"{e['text']} [{e['source']}]")
    return {"answer":lines or ["Insufficient supported evidence."],"trace":s["trace"]+["synthesize"]}

def build():
    g=StateGraph(State)
    for name,fn in [("plan",planner),("tool",run_tool),("answer",answer)]:
        g.add_node(name,fn)
    g.add_edge(START,"plan")
    g.add_conditional_edges("plan",route,{"tool":"tool","answer":"answer"})
    g.add_conditional_edges("tool",route,{"tool":"tool","answer":"answer"})
    g.add_edge("answer",END)
    return g.compile(checkpointer=MemorySaver())

def investigate(question):
    start=time.perf_counter()
    # Isolated checkpoint scope per request; no cross-user state leakage.
    result=build().invoke({"question":question},{"configurable":{"thread_id":str(uuid.uuid4())},"recursion_limit":20})
    return {"question":question,"tools":result["completed"],"answer":result["answer"],
            "evidence":result["evidence"],"errors":result["errors"],"trace":result["trace"],
            "warning":"Review similarity is not proof of causation.",
            "elapsed_ms":round((time.perf_counter()-start)*1000,2)}
