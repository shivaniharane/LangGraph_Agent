# 🦜🔗 LangGraph Agent — Stateful AI Workflows with Memory & Tool Use

> Build stateful, multi-actor AI agents using LangGraph — progressing from a simple single-LLM chatbot to a tool-enabled agent with persistent memory, all the way to a multi-agent sentiment routing system.

---

## 📌 Table of Contents

- [What is this project?](#-what-is-this-project)
- [Why LangGraph?](#-why-langgraph)
- [Core Concepts](#-core-concepts)
- [Project Stages Overview](#-project-stages-overview)
- [Flowcharts](#-flowcharts)
- [Project Structure](#-project-structure)
- [Tech Stack & Tools](#-tech-stack--tools)
- [Stage 1: Single LLM Agent](#-stage-1-single-llm-agent)
- [Stage 2: Agent with Tools (Tavily Search)](#-stage-2-agent-with-tools-tavily-search)
- [Stage 3: Agent with Persistent Memory](#-stage-3-agent-with-persistent-memory)
- [Stage 4: Multi-LLM Agent — Sentiment Router](#-stage-4-multi-llm-agent--sentiment-router)
- [Setup & Installation](#-setup--installation)
- [Running on Google Colab](#-running-on-google-colab)
- [API Keys Required](#-api-keys-required)
- [Sample Outputs](#-sample-outputs)
- [Limitations](#-limitations)
- [How Limitations Can Be Resolved](#-how-limitations-can-be-resolved)
- [Key Concepts for Beginners](#-key-concepts-for-beginners)
- [LangGraph vs Other Frameworks](#-langgraph-vs-other-frameworks)
- [Contributing](#-contributing)

---

## 🧠 What is this project?

This project is a **step-by-step exploration of LangGraph** — a Python library for building stateful, graph-based AI agent workflows. It is structured as a learning notebook, walking through **4 progressively complex agent architectures**:

| Stage | What it does |
|---|---|
| 1 | Simple chatbot — single LLM node |
| 2 | Chatbot + real-time web search via Tavily |
| 3 | Chatbot + web search + persistent conversation memory |
| 4 | Multi-LLM routing system — classifies sentiment, routes to different agents |

By the end, you understand how to build production-grade stateful AI agents using graphs, nodes, edges, and state management.

---

## 💡 Why LangGraph?

Most LLM frameworks (like simple LangChain chains) are **linear** — input goes in, output comes out, done. But real-world AI agents need to:

- **Loop** — retry, reflect, or check a tool result before answering
- **Branch** — take different paths based on conditions (e.g., route positive vs negative feedback differently)
- **Remember** — persist conversation context across multiple sessions
- **Coordinate** — have multiple specialized agents collaborate

LangGraph solves all of this by modeling agent workflows as a **directed graph** where:
- **Nodes** = units of work (LLM calls, tool calls, logic functions)
- **Edges** = transitions between nodes (fixed or conditional)
- **State** = shared memory updated at each step

This makes LangGraph ideal for:
- 🤖 Conversational AI with memory
- 🔁 Agentic loops (reason → act → observe → repeat)
- 🌿 Conditional branching based on LLM output
- 🏭 Production pipelines with checkpointing and recovery

---

## 📖 Core Concepts

### 1. 🔵 Nodes
Nodes are **Python functions** that do one specific job. Each node:
- Receives the current **State** as input
- Performs work (calls an LLM, runs a tool, applies logic)
- Returns an **update** to the State

```python
def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}
```

### 2. ➡️ Edges
Edges define **how the graph moves** from one node to another.

- **Fixed Edge** — always goes from Node A to Node B
  ```python
  graph_builder.add_edge("chatbot", END)
  ```

- **Conditional Edge** — decides the next node based on the current state
  ```python
  graph_builder.add_conditional_edges("chatbot", tools_condition)
  # If LLM called a tool → go to "tools" node
  # If no tool call → go to END
  ```

### 3. 📦 State
The State is a **shared dictionary** that all nodes read from and write to. It persists across the entire execution of the graph.

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
    # add_messages means new messages are APPENDED, not overwritten
```

### 4. 💾 Checkpointer (Memory)
A Checkpointer **saves the state** after every step. When the graph is called again with the same `thread_id`, it **restores the previous state** — giving the agent persistent memory.

```python
from langgraph.checkpoint.memory import MemorySaver
graph = graph_builder.compile(checkpointer=MemorySaver())
```

---

## 🗂️ Project Stages Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                    LangGraph Agent — 4 Stages                    │
│                                                                  │
│  Stage 1          Stage 2          Stage 3          Stage 4      │
│  ─────────        ─────────        ─────────        ─────────    │
│  Single LLM  →   LLM +       →   LLM +        →   Multi-LLM    │
│  Chatbot         Tools            Tools +           Sentiment    │
│                  (Tavily)         Memory            Router       │
│                                   (MemorySaver)                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🗺️ Flowcharts

### Stage 1: Single LLM Agent

```
  ┌───────┐        ┌──────────┐        ┌─────┐
  │ START │───────▶│ chatbot  │───────▶│ END │
  └───────┘        │  (LLM)   │        └─────┘
                   └──────────┘

  Flow: User message → LLM responds → Done
  State: { messages: [...] }
```

---

### Stage 2: Agent with Tools (Tavily Search)

```
  ┌───────┐
  │ START │
  └───┬───┘
      │
      ▼
  ┌──────────┐   has tool call?   ┌───────────┐
  │ chatbot  │───────YES─────────▶│   tools   │
  │  (LLM)   │                    │  (Tavily) │
  └──────────┘◀──────────────────┘└───────────┘
      │
      │ no tool call
      ▼
  ┌─────┐
  │ END │
  └─────┘

  Flow: LLM decides if it needs to search the web.
        If YES → runs Tavily search → returns result to LLM → LLM answers.
        If NO  → LLM answers directly from its knowledge.

  Key: The loop between chatbot ↔ tools can run multiple times
       until the LLM is satisfied with the information it has.
```

---

### Stage 3: Agent with Memory

```
  ┌───────┐
  │ START │
  └───┬───┘
      │
      ▼
  ┌──────────┐   has tool call?   ┌───────────┐
  │ chatbot  │───────YES─────────▶│   tools   │
  │  (LLM)   │                    │  (Tavily) │
  └──────────┘◀───────────────────┴───────────┘
      │
      │ no tool call
      ▼
  ┌─────┐        ┌────────────────────────┐
  │ END │        │  MemorySaver           │
  └─────┘        │  Checkpointer          │
                 │  thread_id: "User_1"   │
                 │                        │
                 │  Saves full state      │
                 │  after every step.     │
                 │  Next call with same   │
                 │  thread_id restores    │
                 │  conversation history. │
                 └────────────────────────┘

  Thread ID Isolation:
  ┌────────────────┐    ┌────────────────┐
  │ thread: User_1 │    │ thread: User_2 │
  │ "Hi, I'm Sam"  │    │ (no history)   │
  │ "My name?"→Sam │    │ "My name?"→?   │
  └────────────────┘    └────────────────┘
```

---

### Stage 4: Multi-LLM Sentiment Router

```
                   ┌──────────────────────┐
                   │   User Feedback      │
                   │  (text input)        │
                   └──────────┬───────────┘
                              │
                              ▼
                   ┌──────────────────────┐
                   │   classify node      │
                   │  (Sentiment LLM)     │
                   │                      │
                   │  "Is this positive   │
                   │   or negative?"      │
                   └──────────┬───────────┘
                              │
               ┌──────────────┴──────────────┐
               │                             │
        sentiment=positive           sentiment=negative
               │                             │
               ▼                             ▼
  ┌────────────────────────┐    ┌────────────────────────┐
  │   positive_agent node  │    │   negative_agent node  │
  │   (Thank-you LLM)      │    │   (Apology LLM)        │
  │                        │    │                        │
  │  "Thank you for your   │    │  "We're sorry to hear  │
  │   kind feedback!"      │    │   this. We'll fix it." │
  └───────────┬────────────┘    └────────────┬───────────┘
              │                              │
              └──────────────┬───────────────┘
                             ▼
                          ┌─────┐
                          │ END │
                          └─────┘

  State: { input: str, sentiment: str, output: str }
  Conditional Edge: routes based on sentiment value ("positive"/"negative")
```

---

### Complete Architecture — All Stages Side by Side

```
╔══════════════════════════════════════════════════════════════════════╗
║                    LangGraph Agent — Full Architecture               ║
╠══════════════╦═══════════════╦═════════════════╦════════════════════╣
║  Stage 1     ║   Stage 2     ║    Stage 3      ║     Stage 4        ║
║  Basic Chat  ║   + Search    ║  + Memory       ║   Multi-Agent      ║
╠══════════════╬═══════════════╬═════════════════╬════════════════════╣
║ START        ║ START         ║ START           ║ Input Feedback     ║
║   │          ║   │           ║   │             ║        │           ║
║   ▼          ║   ▼           ║   ▼             ║        ▼           ║
║ chatbot      ║ chatbot ◀─┐  ║ chatbot ◀─┐    ║   classify LLM     ║
║   │          ║   │       │  ║   │       │     ║   (pos/neg?)       ║
║   ▼          ║   │ tool? │  ║   │ tool? │     ║     /      \       ║
║ END          ║   ├──YES──┤  ║   ├──YES──┤     ║   pos      neg     ║
║              ║   │       │  ║   │       │     ║    │        │      ║
║              ║   ▼       │  ║   ▼       │     ║  thank    sorry    ║
║              ║ tools─────┘  ║ tools─────┘     ║  agent    agent    ║
║              ║   │          ║   │             ║    │        │      ║
║              ║   NO→END     ║   NO→END        ║    └──▶ END ◀──┘   ║
║              ║              ║ + MemorySaver   ║                    ║
╚══════════════╩═══════════════╩═════════════════╩════════════════════╝
```

---

## 📁 Project Structure

```
langgraph-agent/
│
├── LangGraph_Agent.ipynb       # Main Colab notebook (all 4 stages)
├── requirements.txt            # All Python dependencies
├── README.md                   # This file
└── .env (optional)             # API keys for local development
                                # ⚠️ Never commit .env to GitHub
```

---

## 🛠️ Tech Stack & Tools

| Tool / Library | Version | Purpose |
|---|---|---|
| **LangGraph** | ≥ 0.2.0 | Graph-based agent orchestration framework |
| **LangChain OpenAI** | ≥ 0.1.0 | ChatOpenAI LLM integration |
| **LangChain Community** | ≥ 0.2.0 | TavilySearchResults and other community tools |
| **LangChain Core** | ≥ 0.2.0 | PromptTemplate, core abstractions |
| **OpenAI** | ≥ 1.30.0 | OpenAI Python SDK |
| **Tavily Python** | ≥ 0.3.0 | Real-time web search API client |
| **Python** | 3.10+ | Runtime environment |
| **Google Colab** | — | Cloud notebook environment |

### Why LangGraph?

| Feature | LangGraph | Simple LangChain Chain |
|---|---|---|
| Cycles / Loops | ✅ Yes | ❌ No (DAG only) |
| Conditional branching | ✅ Yes | ❌ Limited |
| Persistent memory | ✅ Built-in checkpointing | ❌ Manual |
| Multi-agent coordination | ✅ Native | ❌ Complex |
| State management | ✅ Typed state dict | ❌ None |
| Human-in-the-loop | ✅ Supported | ❌ Not built-in |

### Why Tavily Search?

Tavily is an **AI-optimized search engine** designed specifically for LLM agents. Unlike raw Google search (which returns HTML), Tavily:
- Returns **clean, summarized text** ready for LLM consumption
- Provides **structured results** with title, URL, and content
- Has a **generous free tier** (1,000 searches/month)
- Is natively supported by LangChain via `TavilySearchResults`

### Why MemorySaver?

`MemorySaver` is LangGraph's **in-memory checkpointer** that:
- Saves the full graph state after every node execution
- Restores state when the same `thread_id` is used again
- Enables true **multi-turn conversation** with context retention
- Is ideal for development/experiments (use `SqliteSaver` or `PostgresSaver` for production)

---

## 🤖 Stage 1: Single LLM Agent

**What it does:** A minimal chatbot using LangGraph's `StateGraph`. One node, two edges (START → chatbot → END).

**Key code pattern:**
```python
class State(TypedDict):
    messages: Annotated[list, add_messages]  # append-only message list

def chatbot(state: State):
    return {"messages": [llm.invoke(state["messages"])]}

graph_builder = StateGraph(State)
graph_builder.add_node("chatbot", chatbot)
graph_builder.add_edge(START, "chatbot")
graph_builder.add_edge("chatbot", END)
graph = graph_builder.compile()
```

**What to learn here:**
- How `StateGraph` is structured
- How `add_messages` accumulates messages without overwriting
- How to compile and stream a graph

---

## 🔍 Stage 2: Agent with Tools (Tavily Search)

**What it does:** The chatbot can now search the web. If the LLM decides it needs current information, it calls Tavily, gets results, and incorporates them into its answer.

**Key additions:**
```python
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import ToolNode, tools_condition

tool = TavilySearchResults(max_results=2)
llm_with_tools = llm.bind_tools([tool])   # LLM now knows about the tool

tool_node = ToolNode(tools=[tool])         # Node that executes tool calls
graph_builder.add_node("tools", tool_node)

# Conditional edge: if LLM made a tool call → go to tools, else → END
graph_builder.add_conditional_edges("chatbot", tools_condition)

# After tool runs, return to chatbot to process the result
graph_builder.add_edge("tools", "chatbot")
```

**What to learn here:**
- How `bind_tools` teaches the LLM what tools exist
- How `ToolNode` automatically executes tool calls
- How `tools_condition` creates the LLM ↔ tool loop
- How conditional edges work

---

## 💾 Stage 3: Agent with Persistent Memory

**What it does:** Every conversation is saved and restored using `MemorySaver`. Each user gets their own isolated memory via a unique `thread_id`.

**Key addition:**
```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
graph = graph_builder.compile(checkpointer=memory)  # enable checkpointing

# Thread ID isolates each user's conversation
config = {"configurable": {"thread_id": "User_1"}}

# First message — introduces name
graph.stream({"messages": [("user", "Hi, my name is Shivani")]}, config)

# Second message — agent remembers the name
graph.stream({"messages": [("user", "Do you know my name?")]}, config)
# → "Yes, your name is Shivani!"

# Different thread — no memory of previous conversation
config2 = {"configurable": {"thread_id": "User_2"}}
graph.stream({"messages": [("user", "Do you know my name?")]}, config2)
# → "I don't know your name yet."
```

**State snapshot:**
```python
snapshot = graph.get_state(config)
# Returns the complete saved state for that thread
# Includes full message history, metadata, etc.
```

**What to learn here:**
- How `MemorySaver` checkpoints state after every step
- How `thread_id` isolates different users' conversations
- How to inspect state snapshots
- Why in-memory checkpointers are not suitable for production

---

## 🔀 Stage 4: Multi-LLM Agent — Sentiment Router

**What it does:** A dedicated **classifier LLM** reads customer feedback, determines if it's positive or negative, and routes it to a specialized response agent. Each of the 3 nodes runs its own LLM call with a custom prompt.

**State design:**
```python
class AgentState(TypedDict):
    input: str       # The original customer feedback
    sentiment: str   # "positive" or "negative" — set by classifier
    output: str      # The final response — set by response agent
```

**Three specialized agents:**
```python
# Agent 1: Classifier
def classify_feedback(state):
    # Uses PromptTemplate to ask: "Is this positive or negative?"
    # Sets state["sentiment"] = "positive" or "negative"

# Agent 2: Thank-you responder
def handle_positive_feedback(state):
    # Only reached if sentiment == "positive"
    # Generates a warm thank-you message

# Agent 3: Apology responder
def handle_negative_feedback(state):
    # Only reached if sentiment == "negative"
    # Generates an empathetic apology and improvement promise
```

**Routing logic:**
```python
workflow.add_conditional_edges(
    "classify",
    lambda x: x["sentiment"],       # read sentiment from state
    {
        "positive": "positive_agent",
        "negative": "negative_agent"
    }
)
```

**What to learn here:**
- How to build a **multi-agent routing system**
- How different agents can have different prompts and purposes
- How `AgentState` can carry more than just messages
- How conditional edges route based on LLM output

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or higher
- An [OpenAI API key](https://platform.openai.com/api-keys)
- A [Tavily API key](https://tavily.com/) (free tier: 1,000 searches/month)
- pip

### Step 1: Clone the repository
```bash
git clone https://github.com/your-username/langgraph-agent.git
cd langgraph-agent
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Set up API keys (local development)
Create a `.env` file in the project root:
```
OPENAI_API_KEY=sk-your-openai-key-here
TAVILY_API_KEY=tvly-your-tavily-key-here
```

Then load them in your script:
```python
from dotenv import load_dotenv
load_dotenv()
# Both keys are now available as environment variables
```

### Step 4: Run the notebook
Open `LangGraph_Agent.ipynb` in Jupyter or VS Code and run all cells.

---

## ☁️ Running on Google Colab

This notebook is designed for **Google Colab**. Follow these steps:

### Step 1: Upload the notebook
Go to [colab.research.google.com](https://colab.research.google.com) → File → Upload Notebook

### Step 2: Store both API keys in Colab Secrets
1. Click the 🔑 **Secrets** icon in the left sidebar
2. Add **Secret 1**: Name = `OpenAI`, Value = your OpenAI key
3. Add **Secret 2**: Name = `tavily`, Value = your Tavily key
4. Toggle **Notebook access** to ON for both

### Step 3: Keys are fetched automatically in the notebook
```python
from google.colab import userdata
os.environ['OPENAI_API_KEY'] = userdata.get('OpenAI')
os.environ['TAVILY_API_KEY'] = userdata.get('tavily')
```

### Step 4: Install dependencies (first cells)
```python
!pip install langgraph langchain_openai openai
!pip install tavily-python langchain_community
```

### Step 5: Run all cells
Runtime → Run all (`Ctrl+F9`)

---

## 🔑 API Keys Required

| Key | Where to Get It | Free Tier |
|---|---|---|
| `OPENAI_API_KEY` | [platform.openai.com/api-keys](https://platform.openai.com/api-keys) | Pay-per-use (gpt-4o-mini is very cheap) |
| `TAVILY_API_KEY` | [tavily.com](https://tavily.com/) | 1,000 free searches/month |

---

## 📄 Sample Outputs

### Stage 1 & 2 — Basic Chatbot
```
User: What do you know about AI?
Assistant: Artificial Intelligence (AI) refers to the simulation of human
intelligence in machines... [detailed response]
```

### Stage 3 — Memory Demo
```
Turn 1:
User: Hi, my name is Shivani
Assistant: Hi Shivani! Nice to meet you. How can I help you today?

Turn 2 (same thread_id):
User: Do you know my name?
Assistant: Yes, your name is Shivani! You mentioned it at the start of
our conversation.

Turn 3 (different thread_id: "User_2"):
User: Do you know my name?
Assistant: I don't know your name yet! Could you tell me what it is?
```

### Stage 4 — Sentiment Router
```
Input: "I absolutely loved the service! The staff were friendly..."
Sentiment: positive
Output: "Thank you so much for your wonderful feedback! We're thrilled
to hear that you had such a great experience with our staff..."

Input: "The service was slow, and the staff seemed disinterested..."
Sentiment: negative
Output: "We sincerely apologize for the experience you had. This is not
the standard of service we strive for. We will address this immediately..."
```

---

## ⚠️ Limitations

### 1. In-Memory Checkpointer is Not Production-Ready
**What happens:** `MemorySaver` stores conversation state in RAM. When the Python process restarts (Colab session ends, server reboots), all memory is permanently lost.

**Why it matters:** In a real application with multiple users, you need memory to survive server restarts and scale across multiple processes.

---

### 2. No Human-in-the-Loop Interruption
**What happens:** The graph runs from START to END without any pause for human review or approval. There's no way to inspect or modify the agent's plan mid-execution.

**Why it matters:** For high-stakes tasks (e.g., sending emails, making purchases), you'd want a human to approve the agent's intended action before it executes.

---

### 3. Single Thread per Conversation
**What happens:** Each `thread_id` represents one linear conversation. There is no support for branching conversations or forking a conversation into multiple parallel threads.

---

### 4. Tavily Free Tier Limit
**What happens:** The free Tavily plan allows only **1,000 searches per month**. A busy agent running many queries can exhaust this quickly.

---

### 5. No Streaming UI
**What happens:** Output is printed to the console using `event["messages"][-1].pretty_print()`. There is no interactive chat interface where the user can type and receive streamed responses naturally.

---

### 6. Sentiment Classifier is Brittle
**What happens:** In Stage 4, the classifier LLM is asked to return exactly `"positive"` or `"negative"`. If it returns `"Positive"` (capitalized), `"very negative"`, or any variation, the conditional edge will fail to match and throw a `KeyError`.

---

### 7. No Error Handling or Retry Logic
**What happens:** If the OpenAI API returns a rate limit error (429) or a network timeout, the entire graph fails immediately with no retry.

---

### 8. `gpt-4o-mini` Knowledge Cutoff
**What happens:** For questions about events after the model's training cutoff, the LLM may hallucinate or give outdated information — even when Tavily is available — if the agent decides not to search.

---

## 🔧 How Limitations Can Be Resolved

### Fix 1: In-Memory → Persistent Database Checkpointer
```python
# Option A: SQLite (local file, great for single-server apps)
from langgraph.checkpoint.sqlite import SqliteSaver
with SqliteSaver.from_conn_string("./chat_memory.db") as memory:
    graph = graph_builder.compile(checkpointer=memory)

# Option B: PostgreSQL (production-grade, multi-server)
from langgraph.checkpoint.postgres import PostgresSaver
memory = PostgresSaver.from_conn_string("postgresql://user:pass@host/db")
graph = graph_builder.compile(checkpointer=memory)
```

---

### Fix 2: Add Human-in-the-Loop with interrupt_before
```python
# Pause before the "tools" node so a human can review the tool call
graph = graph_builder.compile(
    checkpointer=memory,
    interrupt_before=["tools"]  # graph pauses here
)

# Run until the interrupt
graph.stream({"messages": [("user", "Search for AI news")]}, config)

# Human reviews, then resumes
graph.stream(None, config)  # pass None to resume from checkpoint
```

---

### Fix 3: Robust Sentiment Classifier with Output Parsing
```python
def classify_feedback(state):
    llm = ChatOpenAI()
    prompt = PromptTemplate.from_template("""
    Classify this feedback as EXACTLY one word: positive or negative.
    Do not include any other text. Just one word.

    Feedback: {input}
    Classification:
    """)
    chain = prompt | llm
    response = chain.invoke({"input": state["input"]})
    # Normalize: strip whitespace, lowercase, handle edge cases
    sentiment = response.content.strip().lower()
    if "positive" in sentiment:
        sentiment = "positive"
    elif "negative" in sentiment:
        sentiment = "negative"
    else:
        sentiment = "negative"  # safe default
    return {"sentiment": sentiment, "input": state["input"]}
```

---

### Fix 4: Replace/Supplement Tavily with Alternative Search Tools
```python
# Option A: DuckDuckGo (completely free, no API key needed)
from langchain_community.tools import DuckDuckGoSearchRun
tool = DuckDuckGoSearchRun()

# Option B: SerperDev (generous free tier, 2,500 searches/month)
from crewai_tools import SerperDevTool  # or langchain_community equivalent
os.environ["SERPER_API_KEY"] = "your-key"

# Option C: Multiple tools (agent picks the best one)
tools = [TavilySearchResults(max_results=2), DuckDuckGoSearchRun()]
llm_with_tools = llm.bind_tools(tools)
```

---

### Fix 5: Add a Streaming Chat UI with Gradio
```python
# pip install gradio
import gradio as gr

def chat(message, history):
    config = {"configurable": {"thread_id": "gradio_user"}}
    response = ""
    for event in graph.stream({"messages": [("user", message)]}, config, stream_mode="values"):
        response = event["messages"][-1].content
    return response

gr.ChatInterface(chat).launch()
```

---

### Fix 6: Add Retry Logic for API Errors
```python
import time
from openai import RateLimitError

def chatbot_with_retry(state: State, retries=3):
    for attempt in range(retries):
        try:
            return {"messages": [llm_with_tools.invoke(state["messages"])]}
        except RateLimitError:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)  # exponential backoff: 1s, 2s, 4s
            else:
                raise
```

---

## 📚 Key Concepts for Beginners

### What is a Graph in this context?
A graph is a **network of connected nodes**. In LangGraph, it models your AI workflow visually and logically. Instead of writing a long sequential script, you define:
- What each step does (nodes)
- How steps connect (edges)
- What information passes between them (state)

### What is TypedDict?
`TypedDict` is a Python type hint that lets you define a dictionary with **specific, named keys and their types**. LangGraph uses it to define the State:
```python
class State(TypedDict):
    messages: list   # key "messages" must be a list
    sentiment: str   # key "sentiment" must be a string
```

### What is `add_messages`?
`add_messages` is a LangGraph reducer function. When a node returns new messages, instead of replacing the whole `messages` list, it **appends** the new messages. This is what allows the agent to maintain a conversation history.

### What is `bind_tools`?
`bind_tools` tells the LLM what tools it has access to. It injects the tool descriptions into the LLM's system prompt, enabling the LLM to generate structured "tool call" outputs that LangGraph then executes automatically.

### What is a Conditional Edge?
A normal edge always goes from A to B. A conditional edge **checks the state** and decides which node to go to next. This is what enables branching (like routing positive vs negative feedback to different agents).

### What is `stream_mode="values"`?
`stream_mode="values"` makes the graph emit the **full state** after every node execution. The alternative `stream_mode="updates"` emits only the **changes** each node made. Use `"values"` when you want to display the latest message after each step.

### What is a PromptTemplate?
A `PromptTemplate` is a reusable text template with placeholders:
```python
template = PromptTemplate.from_template("Classify this: {input}")
prompt = template.format(input="I love this product!")
# → "Classify this: I love this product!"
```
It makes it easy to reuse the same prompt structure with different inputs.

---

## ⚖️ LangGraph vs Other Frameworks

| Feature | LangGraph | CrewAI | AutoGen | Simple LangChain |
|---|---|---|---|---|
| Graph-based flow | ✅ | ❌ | ❌ | ❌ |
| Cycles / loops | ✅ | ❌ | ✅ | ❌ |
| Built-in memory | ✅ | ❌ | ✅ | ❌ |
| Multi-agent | ✅ | ✅ | ✅ | ❌ |
| Human-in-the-loop | ✅ | ❌ | ✅ | ❌ |
| Production checkpointing | ✅ | ❌ | ❌ | ❌ |
| Learning curve | Medium | Low | High | Low |
| Best for | Complex flows | Sequential tasks | Conversational agents | Simple chains |

---

## 🤝 Contributing

Contributions are welcome! Ideas for extending this project:

- 🖥️ Add a **Gradio or Streamlit UI** for interactive chatting
- 🗄️ Replace `MemorySaver` with **SQLite or PostgreSQL** for production memory
- 🌐 Add **DuckDuckGo** as a free fallback search tool
- 🧠 Add a **planning node** that breaks complex tasks into subtasks before executing
- 👤 Add **human-in-the-loop** approval before tool calls execute
- 📊 Add a **logging node** that records all LLM inputs/outputs for debugging
- 🌍 Extend Stage 4 to classify into more categories (e.g., billing, technical, praise)

To contribute:
```bash
# 1. Fork the repository on GitHub
# 2. Create a feature branch
git checkout -b feature/add-gradio-ui

# 3. Make your changes and commit
git commit -m "Add Gradio chat interface for interactive testing"

# 4. Push and open a Pull Request
git push origin feature/add-gradio-ui
```

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [LangGraph](https://github.com/langchain-ai/langgraph) — for the stateful graph agent framework
- [LangChain](https://www.langchain.com/) — for LLM integration abstractions and tools
- [OpenAI](https://openai.com/) — for the gpt-4o-mini model
- [Tavily](https://tavily.com/) — for the AI-optimized web search API

---

*Built with ❤️ using LangGraph, LangChain, and OpenAI*
