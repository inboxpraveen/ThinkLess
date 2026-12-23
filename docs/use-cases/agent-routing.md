---
description: Route LangGraph, LangChain and OpenAI Agents SDK agents to the next step without paying for an LLM call each time.
---

# AI agents and routing

Most agents start the same way. A message comes in, and an LLM is asked: *which of these should handle it?* Billing or support. Search or answer. Continue or ask for more detail.

The model returns one word, and then the actual work begins. If the agent has a router, a guardrail and a check at the end, that is three extra calls per turn, and none of them produce anything the user sees.

These steps repeat more than any other part of an agent, and they have the fewest possible answers. That makes them the easiest to take off the LLM.

## Keep your agent and wrap the client

Habits works underneath your framework, at the HTTP level, so your graph and your prompts stay the same.

=== "LangGraph and LangChain"

    ```python
    from langchain_openai import ChatOpenAI
    from thinkless import habits

    llm = habits.wrap(ChatOpenAI(model="gpt-5-mini"))
    router = llm.with_structured_output(Route)      # your existing router
    ```

=== "OpenAI Agents SDK"

    ```python
    from agents import set_default_openai_client
    from openai import AsyncOpenAI
    from thinkless import habits

    set_default_openai_client(habits.wrap(AsyncOpenAI()))
    ```

=== "Another language"

    ```bash
    pip install "thinkless[server]"
    thinkless habits proxy --upstream https://api.openai.com/v1
    export OPENAI_BASE_URL=http://127.0.0.1:8787/v1
    ```

The router's answers are learned over time. The steps that write, plan or reason are left alone.

## Or write the route yourself

If you know the routes already, you can skip the learning. Here a rule sends tracking questions straight to the tracking step, and everything else goes to the LLM node you have today:

```python
from langgraph.graph import END, START, MessagesState, StateGraph

from thinkless import Choice, Engine
from thinkless.integrations.langgraph import router
from thinkless.providers import Rules

rules = Rules()
rules.match("intent", r"\b(where is my (order|parcel)|tracking)\b", "tracking")

intent = router(
    Engine([rules]),                 # add GLiNER() here to catch more wordings
    Choice("What does the user need?", name="intent",
           options={"tracking": "asks where an order is", "other": "anything else"}),
    {"tracking": "track_order"},
    default="agent",                 # unsure? do what the graph does today
)


def track_order(state: MessagesState) -> dict:
    return {"messages": [("ai", "Your parcel is on its way.")]}


def agent(state: MessagesState) -> dict:
    return {"messages": [("ai", "(your existing LLM node)")]}


graph = StateGraph(MessagesState)
graph.add_node(track_order)
graph.add_node(agent)
graph.add_conditional_edges(START, intent, intent.destinations)
graph.add_edge("track_order", END)
graph.add_edge("agent", END)
app = graph.compile()

print(app.invoke({"messages": [("user", "Where is my parcel?")]})["messages"][-1].content)
```

The `default` is what makes this safe to try. A message ThinkLess is unsure about takes the path it takes now.

There are guides for [LangGraph](../integrations/langgraph.md), the [OpenAI Agents SDK](../integrations/openai-agents.md) and [everything else](../integrations/any-framework.md), including CrewAI, LlamaIndex and Pydantic AI.

## What it will not touch

When the LLM is free to choose which tool to call, Habits always lets it. A wrong tool call can do real damage, so those steps stay with the LLM. Calls that force a single tool just to get structured output are treated as decisions.

## See why your agent did something

Agents are hard to debug because the decisions are buried in prompts. An Engine records each one with the answer, how sure it was, which model gave it, how long it took and what it cost. Habits logs each of its answers with how sure it was. `thinkless trace view` opens the record in your browser, and [tracing](../concepts/tracing.md) explains how to send it to the monitoring tools you already use.
