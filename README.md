# 🛡️ SentinelAI – Multi-Agent Incident Intelligence Platform

<div align="center">

![SentinelAI](https://img.shields.io/badge/SentinelAI-v1.0.0-6366f1?style=for-the-badge&logo=shield&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2.0+-FF6B6B?style=for-the-badge)
![Gemini](https://img.shields.io/badge/Google_Gemini-2.5_Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

**A production-quality Proof of Concept demonstrating Agentic AI orchestration in an enterprise IT support environment. Six specialized AI agents collaborate via LangGraph to analyze production incidents, identify root causes, and generate executive-quality reports.**

</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architecture](#-architecture)
- [LangGraph Workflow](#-langgraph-workflow)
- [Agent Descriptions](#-agent-descriptions)
- [Project Structure](#-project-structure)
- [Setup Instructions](#-setup-instructions)
- [Google AI Studio Configuration](#-google-ai-studio-configuration)
- [Running the Application](#-running-the-application)
- [Using the Application](#-using-the-application)
- [Sample Scenarios](#-sample-scenarios)
- [Environment Variables](#-environment-variables)
- [Key Design Decisions](#-key-design-decisions)
- [Future Improvements](#-future-improvements)
- [Learning Resources](#-learning-resources)

---

## 🎯 Overview

SentinelAI demonstrates how Agentic AI transforms incident response from a manual, time-consuming process into an intelligent, automated pipeline. Instead of a single monolithic LLM prompt, SentinelAI uses **six specialized AI agents** that each perform exactly one task and pass structured outputs to the next agent.

### What Makes This Different from a Chatbot?

| Traditional Chatbot | SentinelAI Agentic Approach |
|---------------------|------------------------------|
| One LLM call, one response | Six specialized agents, six targeted responses |
| Unstructured output | Typed, validated structured outputs (TypedDict) |
| No state management | Shared TypedDict state flowing through the graph |
| No quality gates | Evidence Validation agent prevents hallucination |
| Free-form reasoning | Explicit reasoning chain with confidence scores |
| One-size-fits-all prompt | Specialized prompts for each cognitive task |

### Core Capabilities

- 🔍 **Intelligent Incident Classification** – Type, severity, category, business impact
- 📅 **Log Timeline Extraction** – Noise filtering, chronological event ordering
- 🔬 **Evidence Quality Assessment** – Prevents premature conclusions
- 🎯 **Root Cause Analysis** – Structured reasoning chain with confidence scoring
- 💡 **Tiered Recommendations** – Immediate, preventive, monitoring, best practices
- 📝 **Executive Report Generation** – Professional Markdown reports with download

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    PRESENTATION LAYER                                    │
│              Streamlit Enterprise Dashboard (app.py)                     │
│    • Dark glassmorphism UI    • Real-time agent progress indicators      │
│    • Interactive dashboard    • Downloadable Markdown reports            │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────┐
│                    ORCHESTRATION LAYER                                   │
│              LangGraph StateGraph (workflow/graph.py)                    │
│                                                                          │
│  [START] → [Agent 1] → [Agent 2] → [Agent 3] → [Agent 4] → [Agent 5]  │
│                                                          ↓               │
│                                                      [Agent 6] → [END]  │
│                                                                          │
│  Shared State: SentinelState TypedDict flows through all nodes           │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────┐
│                    AGENT LAYER (6 Specialized Nodes)                     │
│                                                                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐                    │
│  │  Incident   │  │  Timeline   │  │  Evidence   │                    │
│  │   Intake    │→ │ Extraction  │→ │ Validation  │                    │
│  │  Agent (1)  │  │  Agent (2)  │  │  Agent (3)  │                    │
│  └─────────────┘  └─────────────┘  └──────┬──────┘                    │
│                                            │                             │
│  ┌─────────────┐  ┌─────────────┐  ┌──────▼──────┐                    │
│  │   Report    │  │ Recommend-  │  │ Root Cause  │                    │
│  │ Generation  │← │   ation     │← │  Analysis   │                    │
│  │  Agent (6)  │  │  Agent (5)  │  │  Agent (4)  │                    │
│  └─────────────┘  └─────────────┘  └─────────────┘                    │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────┐
│                    INFRASTRUCTURE LAYER                                  │
│                                                                          │
│  config/settings.py    core/gemini_client.py    core/state.py           │
│  Centralized config    Singleton Gemini client   TypedDict definitions   │
│                                                                          │
│  utils/json_parser.py  utils/log_processor.py   utils/report_formatter.py │
│  LLM JSON extraction   Log preprocessing         Report formatting       │
│                                                                          │
│  prompts/*.py (6 files) – One prompt template per agent                  │
└──────────────────────────────────────────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────┐
│                    EXTERNAL SERVICES                                     │
│           Google Gemini API (via google-generativeai SDK)                │
│           Single model, single client, shared across all agents          │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## 🔄 LangGraph Workflow

LangGraph is the orchestration framework that connects the six agents into a stateful workflow. Here's how it works:

### State Flow Diagram

```
SentinelState (TypedDict)
├── raw_incident_text     ← User input (initial)
├── raw_log_content       ← Uploaded log (initial)
│
├── incident_summary      ← Populated by Agent 1
├── timeline              ← Populated by Agent 2
├── evidence_assessment   ← Populated by Agent 3
├── root_cause_analysis   ← Populated by Agent 4
├── recommendations       ← Populated by Agent 5
└── final_report          ← Populated by Agent 6 (Markdown string)
```

### How LangGraph Nodes Work

```python
# Every agent is a LangGraph "node" – just a Python function
def run_incident_intake_agent(state: SentinelState) -> dict:
    # 1. READ from state
    raw_text = state["raw_incident_text"]
    
    # 2. DO computation (call Gemini)
    result = gemini_client.generate(prompt)
    
    # 3. RETURN only the fields that changed
    return {"incident_summary": parsed_result}
    # LangGraph merges this back into the full state
```

### Graph Construction

```python
graph = StateGraph(SentinelState)
graph.add_node("incident_intake", run_incident_intake_agent)
graph.add_node("timeline_extraction", run_timeline_extraction_agent)
# ... add all 6 nodes

graph.add_edge(START, "incident_intake")
graph.add_edge("incident_intake", "timeline_extraction")
# ... add all edges

compiled = graph.compile()
final_state = compiled.invoke(initial_state)
```

---

## 🤖 Agent Descriptions

### Agent 1 – Incident Intake Agent
**File:** `agents/incident_intake_agent.py` | **Prompt:** `prompts/incident_intake_prompt.py`

**Responsibility:** First contact with the raw incident data. Classifies and structures the incident.

**Inputs:** `raw_incident_text`, `raw_log_content`

**Outputs:** `IncidentSummary` containing:
- Incident type, severity (Critical/High/Medium/Low), category
- Affected service name
- Business impact description
- Auto-generated or extracted incident ID
- Professional executive summary

---

### Agent 2 – Timeline Extraction Agent
**File:** `agents/timeline_extraction_agent.py` | **Prompt:** `prompts/timeline_extraction_prompt.py`

**Responsibility:** Transforms raw, noisy logs into a clean chronological timeline.

**Inputs:** `raw_log_content`, `incident_summary` (from Agent 1)

**Outputs:** `List[TimelineEvent]` where each event has:
- Exact timestamp from the log
- Short event description
- Source service/component
- Severity level (INFO/WARN/ERROR/CRITICAL)
- Relevance flag

---

### Agent 3 – Evidence Validation Agent
**File:** `agents/evidence_validation_agent.py` | **Prompt:** `prompts/evidence_validation_prompt.py`

**Responsibility:** Quality gate that evaluates whether available evidence supports root cause analysis.

**Why This Agent Exists:** Prevents the Root Cause Agent from hallucinating confident conclusions when evidence is sparse.

**Inputs:** `timeline`, `incident_summary`

**Outputs:** `EvidenceAssessment` containing:
- Evidence quality rating (Strong/Moderate/Weak/Insufficient)
- Confidence score (0-100%)
- `can_determine_root_cause` boolean flag
- Supporting evidence list
- Missing information list

---

### Agent 4 – Root Cause Analysis Agent
**File:** `agents/root_cause_agent.py` | **Prompt:** `prompts/root_cause_prompt.py`

**Responsibility:** The reasoning engine. Synthesizes all prior outputs to identify the root cause.

**Inputs:** `incident_summary`, `timeline`, `evidence_assessment`

**Outputs:** `RootCauseAnalysis` containing:
- Primary root cause statement
- Confidence score (0-100%)
- Step-by-step reasoning chain
- Alternative hypotheses
- Contributing factors
- Explicit "insufficient evidence" path

---

### Agent 5 – Recommendation Agent
**File:** `agents/recommendation_agent.py` | **Prompt:** `prompts/recommendation_prompt.py`

**Responsibility:** Transforms diagnostic findings into an actionable remediation plan.

**Inputs:** `incident_summary`, `root_cause_analysis`

**Outputs:** `Recommendations` containing:
- Immediate steps (execute now)
- Rollback procedure (if deployment-related)
- Preventive measures (1-7 days)
- Monitoring improvements (1-2 weeks)
- Estimated resolution time
- Escalation path

---

### Agent 6 – Report Generation Agent
**File:** `agents/report_generation_agent.py` | **Prompt:** `prompts/report_generation_prompt.py`

**Responsibility:** Synthesizes all five previous agent outputs into a professional executive report.

**Inputs:** All prior agent outputs

**Outputs:** `final_report` – A complete Markdown document containing:
- Executive summary, timeline table, evidence assessment
- Root cause analysis with reasoning, confidence score
- Full remediation plan, lessons learned, next steps

---

## 📁 Project Structure

```
SentinelAI/
├── app.py                              # Streamlit entry point (UI)
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── README.md                           # This file
│
├── config/
│   ├── __init__.py
│   └── settings.py                     # Centralized config (env vars, constants)
│
├── core/
│   ├── __init__.py
│   ├── gemini_client.py                # Singleton Gemini API client
│   └── state.py                        # LangGraph TypedDict shared state
│
├── agents/
│   ├── __init__.py
│   ├── incident_intake_agent.py        # Agent 1: Classify & summarize
│   ├── timeline_extraction_agent.py    # Agent 2: Extract timeline
│   ├── evidence_validation_agent.py    # Agent 3: Validate evidence
│   ├── root_cause_agent.py             # Agent 4: Root cause reasoning
│   ├── recommendation_agent.py         # Agent 5: Remediation plan
│   └── report_generation_agent.py      # Agent 6: Executive report
│
├── prompts/
│   ├── __init__.py
│   ├── incident_intake_prompt.py
│   ├── timeline_extraction_prompt.py
│   ├── evidence_validation_prompt.py
│   ├── root_cause_prompt.py
│   ├── recommendation_prompt.py
│   └── report_generation_prompt.py
│
├── workflow/
│   ├── __init__.py
│   └── graph.py                        # LangGraph StateGraph definition
│
├── utils/
│   ├── __init__.py
│   ├── json_parser.py                  # Robust LLM JSON extraction
│   ├── log_processor.py                # Log file preprocessing
│   └── report_formatter.py             # Markdown formatting helpers
│
└── sample_logs/
    ├── database_timeout.txt            # PostgreSQL connection pool failure
    ├── redis_failure.txt               # Redis crash + cache stampede
    ├── auth_failure.txt                # JWT secret rotation failure
    ├── deployment_failure.txt          # Kubernetes CrashLoopBackOff
    ├── api_timeout.txt                 # API timeout cascade
    ├── payment_failure.txt             # Stripe webhook failure
    ├── memory_leak.txt                 # Java OOM kill
    ├── disk_full.txt                   # PostgreSQL WAL disk exhaustion
    └── server_crash.txt                # Kernel panic + server crash
```

---

## ⚙️ Setup Instructions

### Prerequisites

- **Python 3.10 or higher** – LangGraph requires Python 3.10+
- **Google AI Studio account** – Free at [aistudio.google.com](https://aistudio.google.com)
- **pip** – Python package manager
- **Git** (optional) – For version control

### Step 1: Clone or Download

```bash
# If using Git:
git clone <your-repo-url>
cd SentinelAI

# Or navigate to the project directory:
cd "d:\Documents\AI Agent\SentinelAI"
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment (recommended)
python -m venv .venv

# Activate on Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Activate on Windows (Command Prompt)
.venv\Scripts\activate.bat

# Activate on macOS/Linux
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

> **Expected installation time:** 2-5 minutes depending on internet speed.

### Step 4: Configure Environment Variables

```bash
# Copy the template
copy .env.example .env    # Windows
cp .env.example .env      # macOS/Linux

# Edit the .env file and add your API key
# Open .env in any text editor and set:
# GOOGLE_API_KEY=your_actual_api_key_here
```

---

## 🔑 Google AI Studio Configuration

### Getting Your API Key

1. Visit [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Sign in with your Google account
3. Click **"Create API Key"**
4. Copy the generated key
5. Paste it into your `.env` file as `GOOGLE_API_KEY=<your_key>`

### Model Selection

The default model is `gemini-2.5-flash`, which provides an excellent balance of speed, cost, and capability for incident analysis tasks.

Available options in your `.env`:

```env
# Fast, cost-effective (Default - Recommended for presentations)
GEMINI_MODEL=gemini-2.5-flash

# Higher reasoning, slower, more expensive
GEMINI_MODEL=gemini-2.5-pro

# Fastest, lowest cost (for high-volume testing)
GEMINI_MODEL=gemini-1.5-flash
```

### API Usage and Costs

- **Free tier:** Google AI Studio provides a generous free tier (see current limits at aistudio.google.com)
- **One analysis run:** Uses approximately 6 API calls (one per agent)
- **Token usage per run:** Approximately 10,000-30,000 input tokens + 5,000-15,000 output tokens
- **Cost estimate:** With `gemini-2.5-flash` pricing, one full analysis run costs fractions of a cent

---

## 🚀 Running the Application

```bash
# Make sure your virtual environment is activated
# Make sure your .env file has a valid GOOGLE_API_KEY

streamlit run app.py
```

The application will open automatically at **http://localhost:8501**

### Command Line Options

```bash
# Run on a custom port
streamlit run app.py --server.port 8502

# Run in headless mode (no browser auto-open)
streamlit run app.py --server.headless true

# Enable verbose logging
streamlit run app.py --logger.level debug
```

---

## 📖 Using the Application

### Basic Workflow

1. **Open the app** at http://localhost:8501
2. **Select a sample scenario** from the left sidebar (for demos)
   - Or upload your own `.txt` log file
   - Or paste incident text into the text area
3. **Click "🚀 Analyze Incident"**
4. **Watch the agents** execute sequentially with live progress indicators
5. **Review the dashboard** with all analysis results
6. **Download the report** as a Markdown file

### Demo Presentation Tips

- **Use the sidebar scenario selector** to load pre-built realistic logs
- **Start with "🗄️ Database Timeout"** – most relatable to enterprise audiences
- **Point out each agent** activating in the progress panel to demonstrate multi-agent collaboration
- **Show the confidence score** and reasoning chain to demonstrate responsible AI
- **Download and open the Markdown report** to show the professional output quality

---

## 📄 Sample Scenarios

| Scenario | Severity | Incident Type | Key Demonstrations |
|----------|----------|---------------|-------------------|
| Database Timeout | Critical | Infrastructure | Connection pool RCA, cascading failures |
| Redis Failure | High | Cache/Infrastructure | Cache stampede analysis, DB fallback |
| Auth Failure | Critical | Security | JWT issue detection, security implications |
| Deployment Failure | High | Deployment | Rollback recommendations, k8s analysis |
| API Timeout | Critical | Performance | Circuit breaker, timeout cascade |
| Payment Failure | High | Application | Financial impact, webhook analysis |
| Memory Leak | High | Performance | OOM detection, JVM analysis |
| Disk Full | Critical | Storage | WAL log growth, disk exhaustion |
| Server Crash | Critical | Infrastructure | Kernel panic, hardware failure |

---

## 🔧 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GOOGLE_API_KEY` | *(required)* | Your Google AI Studio API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model to use for all agents |
| `GEMINI_TEMPERATURE` | `0.2` | Response randomness (0.0 = deterministic) |
| `GEMINI_MAX_OUTPUT_TOKENS` | `8192` | Max tokens per API response |
| `APP_NAME` | `SentinelAI` | Display name in the UI |
| `APP_VERSION` | `1.0.0` | Version shown in the sidebar |
| `APP_ENV` | `development` | Environment (`development`/`production`) |

---

## 💡 Key Design Decisions

### Why LangGraph?
LangGraph provides a proper state machine for agent orchestration. Unlike a simple loop calling functions in sequence, LangGraph:
- Manages immutable state transitions
- Enables future branching and conditional routing
- Provides built-in checkpointing for long-running workflows
- Produces a visualizable and auditable agent graph

### Why One Gemini Client?
A single `GeminiClient` instance is initialized once and shared across all six agents. This ensures:
- Consistent model and temperature across all agents
- Centralized error handling and retry logic
- No repeated authentication overhead
- Easier debugging (all API calls go through one place)

### Why Evidence Validation (Agent 3)?
This is the most important architectural decision. Without a quality gate, the Root Cause Agent would confidently produce hallucinated root causes when evidence is sparse. Agent 3 creates an explicit "can we trust this analysis?" checkpoint that prevents overconfident conclusions.

### Why Separate Prompts Per Agent?
Each agent has a different cognitive task (classification vs. extraction vs. reasoning). Using one prompt for all tasks produces mediocre results for each. Separate prompts allow each to be:
- Specialized with relevant instructions and examples
- Independently tuned and improved
- Version-controlled and A/B tested separately

---

## 🔮 Future Improvements

### Architecture
- [ ] **Parallel agents:** Run Evidence Validation and Timeline Extraction simultaneously
- [ ] **Conditional routing:** Skip Report Generation if RCA fails
- [ ] **Specialized agents:** Route by incident category (database agent, network agent, etc.)
- [ ] **Human-in-the-loop:** Add approval step before report generation
- [ ] **Checkpointing:** Save workflow state for resumable analysis

### Features
- [ ] **Slack/Teams integration:** Push completed reports directly to channels
- [ ] **JIRA integration:** Auto-create tickets from recommendations
- [ ] **Historical analysis:** Compare current incident to past similar incidents
- [ ] **Multi-file upload:** Analyze logs from multiple services simultaneously
- [ ] **PDF export:** Convert Markdown reports to PDF using pandoc
- [ ] **Incident tracking:** Store and search past incident analyses

### AI & Quality
- [ ] **Few-shot examples:** Add domain-specific examples to prompts
- [ ] **Structured output mode:** Use Gemini's native JSON mode for more reliable parsing
- [ ] **Confidence calibration:** Validate confidence scores against ground truth
- [ ] **Multi-model support:** Allow different agents to use different models

---

## 📚 Learning Resources

### LangGraph
- [LangGraph Documentation](https://python.langchain.com/docs/langgraph)
- [LangGraph Conceptual Guide](https://langchain-ai.github.io/langgraph/concepts/)
- [StateGraph Tutorial](https://langchain-ai.github.io/langgraph/tutorials/introduction/)

### Google Gemini
- [Google AI Studio](https://aistudio.google.com)
- [Gemini API Documentation](https://ai.google.dev/docs)
- [Python SDK Reference](https://ai.google.dev/api/python/google/generativeai)

### Streamlit
- [Streamlit Documentation](https://docs.streamlit.io)
- [Session State Guide](https://docs.streamlit.io/library/api-reference/session-state)
- [st.status (Progress)](https://docs.streamlit.io/library/api-reference/status)

### Agentic AI
- [Patterns for Building LLM-based Systems](https://eugeneyan.com/writing/llm-patterns/)
- [Multi-Agent Systems Overview](https://lilianweng.github.io/posts/2023-06-23-agent/)

---

## 📄 License

This project is a Proof of Concept developed for demonstration and educational purposes.

---

<div align="center">

**SentinelAI v1.0.0** · Built with ❤️ using Google Gemini, LangGraph, and Streamlit

*Demonstrating that Agentic AI is not just a chatbot — it's a collaborative intelligence system.*

</div>
# ResolveOne
