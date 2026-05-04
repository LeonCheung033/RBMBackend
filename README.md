# AMMF — Adaptive Multimodal Memory Framework

A hierarchical long-term memory system for lifelong AI companions, featuring multi-signal fusion retrieval, automated forgetting, proactive scheduling, OpenClaw-compatible skill system, and sandboxed code execution.

> Part of the RBM (Research-Based Module) group project at HKU MPhil program — **C2: Long-term Memory Module**.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Core Features](#core-features)
- [API Reference](#api-reference)
- [Skill System](#skill-system)
- [Sandbox (Code Execution)](#sandbox-code-execution)
- [Evaluation](#evaluation)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Backend                         │
│            59 REST Endpoints · SSE Streaming                 │
├───────────┬───────────┬───────────┬──────────┬──────────────┤
│ Ingestion │ Retrieval │ Forgetting│ Proactive│  Skill &      │
│ Pipeline  │ Service   │ Engine    │Scheduler │  Sandbox      │
├───────────┴───────────┴───────────┴──────────┴──────────────┤
│                Memory Engine (Orchestration)                  │
├───────────┬───────────┬───────────┬─────────────────────────┤
│ SQLite    │ Knowledge │ CAM Graph │ Context Engine          │
│ (CRUD)    │ Graph     │ (Louvain) │ (Stack/Heap)            │
├───────────┴───────────┴───────────┴─────────────────────────┤
│  BM25  │  Vector  │  Graph  │  KG-Anchored  │  Agentic      │
│        │  Search  │Traversal│    Search     │ Retrieval      │
│        └────┬─────┴────┬────┴───────┬───────┴─────┐         │
│             └──────────┴────────────┴─────────────┘         │
│                    RRF / VAF Fusion                          │
│                    + Cross-Encoder Rerank                    │
└─────────────────────────────────────────────────────────────┘
```

**Data flow:**

1. **Ingestion** — User messages enter via `MemoryIngestionPipeline`, which extracts facts, deduplicates, and writes to SQLite + Knowledge Graph + CAM Graph.
2. **Retrieval** — Queries trigger 5 parallel retrieval signals (BM25, Vector, Graph, KG-Anchored, Agentic), fused via RRF/VAF and reranked by a cross-encoder.
3. **Forgetting** — 4 forgetting curves (exp_add, exp, exp_only_time, ebbinghaus) score memory importance; episodic memories degrade into summaries when forgotten.
4. **Proactivity** — Cron-based `ProactiveScheduler` checks for due jobs; `ProactiveDecisionEngine` uses LLM to decide whether and how to initiate contact.
5. **Skills** — LLM detects trigger words in conversation → calls `use_skill` tool → `SkillExecutor` runs the skill (LLM-driven or sandbox code).

---

## Quick Start

### Prerequisites

- Python 3.11+
- API keys for:
  - **LLM** (OpenAI-compatible endpoint, e.g., Volcano Ark, SiliconFlow)
  - **Embedding** (OpenAI-compatible endpoint, e.g., SiliconFlow with BGE-M3)
  - **Reranker** (optional but recommended, e.g., SiliconFlow with BGE-Reranker)

### Step 1: Clone & Install

```bash
git clone https://github.com/LeonCheung033/RBMBackend.git
cd RBMBackend

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r backend/requirements.txt
```

### Step 2: Configure Environment

```bash
cp backend/.env.example backend/.env
```

Edit `backend/.env` and fill in your API keys:

```bash
# Required: LLM configuration
OPENAI_API_KEY=your-llm-api-key
OPENAI_BASE_URL=https://ark-cn-beijing.bytedance.net/api/v3
LLM_MODEL=your-model-endpoint-id

# Required: Embedding configuration
EMBEDDING_API_KEY=your-embedding-api-key
EMBEDDING_ENDPOINT=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=Pro/BAAI/bge-m3

# Optional: Reranker (improves retrieval quality)
RERANKER_API_KEY=your-reranker-api-key
```

### Step 3: Start the Server

```bash
cd backend
python app.py
```

Or use the convenience script from the project root:

```bash
./start.sh
```

The server starts at `http://localhost:8000`.

- **Chat UI**: Open `http://localhost:8000` in a browser
- **API Docs**: Visit `http://localhost:8000/docs` for Swagger UI

### Step 4: Verify It Works

```bash
# Health check
curl http://localhost:8000/api/health

# Add a memory
curl -X POST http://localhost:8000/api/memory/add \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user1", "content": "I love playing basketball on weekends", "layer": "episodic"}'

# Search memories
curl -X POST http://localhost:8000/api/memory/search \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user1", "query": "sports hobbies"}'

# Chat with the companion
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user1", "message": "What do I like to do on weekends?"}'
```

---

## Configuration

All configuration is managed via environment variables in `backend/.env`. See `backend/.env.example` for the full list with defaults.

### LLM Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | LLM provider type (currently OpenAI-compatible) |
| `OPENAI_API_KEY` | *(required)* | Your LLM API key |
| `OPENAI_BASE_URL` | `https://ark-cn-beijing.bytedance.net/api/v3` | API base URL (supports any OpenAI-compatible endpoint) |
| `LLM_MODEL` | *(required)* | Model endpoint ID or model name |

### Embedding Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `EMBEDDING_PROVIDER` | `openai_compatible` | Embedding provider type |
| `EMBEDDING_MODEL` | `Pro/BAAI/bge-m3` | Embedding model name |
| `EMBEDDING_ENDPOINT` | `https://api.siliconflow.cn/v1` | Embedding API endpoint |
| `EMBEDDING_API_KEY` | *(required)* | Embedding API key |
| `EMBEDDING_DIMENSIONS` | `1024` | Embedding vector dimensions |

### Reranker Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | Reranker model name |
| `RERANKER_ENDPOINT` | `https://api.siliconflow.cn/v1` | Reranker API endpoint |
| `RERANKER_API_KEY` | *(optional)* | Reranker API key |

### Memory Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_MEMORIES_PER_USER` | `200` | Max memories before pruning triggers |
| `MAX_CONTEXT_TOKENS` | `16000` | Max tokens for LLM context window |
| `MIN_RECENT_MESSAGES` | `10` | Min recent messages to keep in context |
| `EXTRACTION_MIN_TURNS` | `4` | Min conversation turns before extraction |
| `EXTRACTION_MAX_TURNS` | `12` | Max turns before forced extraction |
| `DEFAULT_FORGETTING_MODE` | `exp_add` | Forgetting curve: `exp_add` / `exp` / `exp_only_time` / `ebbinghaus` |
| `PROFILE_MAX_ITEMS` | `30` | Max profile items per user |
| `MEMORY_CHAR_LIMIT` | `2200` | Max characters per memory entry |
| `SKILL_MIN_QUALITY_SCORE` | `0.7` | Min quality score for auto-created skills |

### Retrieval Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `BM25_K1` | `1.5` | BM25 term frequency saturation |
| `BM25_B` | `0.75` | BM25 document length normalization |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `VAF_ALPHA` | `0.7` | Vector-Anchored Fusion alpha (vector weight) |
| `VAF_SATURATION_K` | `50` | VAF saturation constant |

### Sandbox Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `SANDBOX_ENABLED` | `false` | Enable/disable sandbox code execution |
| `SANDBOX_ENDPOINT` | `http://localhost:8080` | SandboxFusion server endpoint |
| `SANDBOX_TIMEOUT` | `30` | Code execution timeout (seconds) |
| `SANDBOX_MAX_CODE_LENGTH` | `10000` | Max code length (characters) |
| `SANDBOX_ALLOWED_LANGUAGES` | `python,bash,javascript` | Allowed languages (comma-separated) |

### Data & Storage

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_DIR` | `../data` (relative to backend/) | Root data directory for SQLite DB, Cognee data, etc. |

---

## Core Features

### 1. Multi-Signal Fusion Retrieval

Five retrieval signals are fused via Reciprocal Rank Fusion (RRF):

| Signal | Method | Strength |
|--------|--------|----------|
| **BM25 Lexical** | Keyword matching with k1/b tuning | Exact terms, names, dates |
| **Dense Vector** | Cosine similarity via embedding model | Paraphrased queries, semantic search |
| **Graph Traversal** | BFS expansion on CAM Graph | Multi-hop reasoning ("Who likes what") |
| **KG-Anchored Search** | Structured entity-relation queries | Precise entity lookups |
| **Agentic Retrieval** | LLM-planned multi-step retrieval | Complex, multi-faceted queries |

Fusion pipeline: `5 signals → RRF merge → Cross-Encoder rerank → top-K results`

### 2. Hierarchical Memory with Automated Forgetting

**8 Memory Types:**

| Type | Layer | Description |
|------|-------|-------------|
| `episodic` | L0 | Raw conversation events |
| `semantic` | L0 | Extracted facts and knowledge |
| `kv` | L0 | Key-value pairs (preferences, attributes) |
| `atomic_fact` | L0 | Minimal indivisible facts |
| `summary` | L1 | Compressed historical summaries |
| `foresight` | L1 | Predicted future-relevant information |
| `profile` | L1 | User profile attributes |
| `skill` | L1 | Learned skill definitions |

**4 Forgetting Curves:**

| Mode | Formula | Use Case |
|------|---------|----------|
| `exp_add` | `e^(-λt) + importance_bonus` | Default; retrieval reinforces memory |
| `exp` | `e^(-λt)` | Pure time-based decay |
| `exp_only_time` | `e^(-λt)` with no importance factor | Strict time decay |
| `ebbinghaus` | Ebbinghaus spacing effect | Research/evaluation mode |

**Prune-and-Grow:** When episodic memories fall below the forgetting threshold, they are summarized into `summary`-type memories before deletion.

### 3. Proactive Companion Behavior

The proactive system has two components:

1. **ProactiveScheduler** — Cron-based persistent job system:
   - One-time, interval, and recurring jobs
   - Jobs stored as JSON, survive server restarts
   - REST API for job CRUD

2. **ProactiveDecisionEngine** — LLM-driven decision making:
   - Takes user context (recent messages, time of day, profile, active goals)
   - LLM decides whether to initiate, what to say, and priority
   - Falls back to rule-based decisions (morning greeting, evening check-in) if LLM is unavailable

### 4. Context Management (Stack/Heap)

- **Stack** — Working memory: recent messages, active topics, current emotions
- **Heap** — Long-term memory: retrieved memories, user profile, skills
- **Token Budget** — Each section has a token budget to prevent context overflow
- **Context Fencing** — Cross-topic isolation prevents contamination between conversation topics

---

## API Reference

### Memory Operations

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/memory/add` | Add a single memory |
| POST | `/api/memory/add-multimodal` | Add memory with image/audio |
| POST | `/api/memory/search` | Hybrid search across all signals |
| GET | `/api/memory/all/{user_id}` | List all memories for a user |
| DELETE | `/api/memory/{memory_id}` | Delete a specific memory |
| POST | `/api/memory/consolidate` | Trigger memory consolidation |
| POST | `/api/session/end` | End a session and trigger extraction |
| POST | `/api/memory/chat` | Chat-based memory interaction |
| GET | `/api/memory/types` | List available memory types |
| GET | `/api/memory/events/{user_id}` | Get memory event stream |

**Example — Add a memory:**

```bash
curl -X POST http://localhost:8000/api/memory/add \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user1",
    "content": "User prefers dark mode in all applications",
    "layer": "episodic",
    "metadata": {"source": "chat", "confidence": 0.9}
  }'
```

**Example — Search memories:**

```bash
curl -X POST http://localhost:8000/api/memory/search \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user1",
    "query": "UI preferences",
    "top_k": 5
  }'
```

### Chat & Companion

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/chat` | Chat with companion (SSE streaming) |
| GET | `/api/chat/history/{user_id}` | Get chat history |
| POST | `/api/chat/reset/{user_id}` | Reset chat session |
| POST | `/api/chat/new-topic` | Start a new conversation topic |
| GET | `/api/chat/stats/{user_id}` | Chat statistics |
| GET | `/api/chat/context-viz/{user_id}` | Visualize context stack/heap |
| POST | `/api/chat/expressive` | Expressive chat with persona |
| POST | `/api/chat/voice` | Voice input chat (Whisper) |
| POST | `/api/emotion/analyze` | Analyze user emotion |
| GET | `/api/companion/suggest/{user_id}` | Get companion suggestion |
| POST | `/api/companion/proactive-check/{user_id}` | Check if companion should initiate |
| GET | `/api/companion/events/{user_id}` | Companion event stream |
| GET | `/api/companion/state/{user_id}` | Companion state |

**Example — Chat (SSE streaming):**

```bash
curl -N http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user1", "message": "What are my hobbies?"}'
```

The response is Server-Sent Events (SSE) with the following event types:
- `{"type": "status", "step": "context", "label": "..."}` — Processing step
- `{"type": "token", "text": "..."}` — Streaming token
- `{"type": "tool", "name": "...", "args": {...}}` — Tool call
- `{"type": "error", "error": "..."}` — Error
- `{"type": "done"}` — Stream complete

### Graph & Visualization

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/graph/data` | Get CAM Graph data for visualization |

### Profile & Skills (Legacy)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/profile/{user_id}` | Get user profile |
| POST | `/api/profile/update/{user_id}` | Update user profile |
| GET | `/api/skill/list/{user_id}` | List user skills (legacy) |
| POST | `/api/skill/create` | Create a skill (legacy) |
| GET | `/api/skill/search` | Search skills (legacy) |

### Skill System (OpenClaw-compatible)

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/skills` | List all available skills |
| GET | `/api/skills/{skill_name}` | Get skill details |
| POST | `/api/skills/{skill_name}/execute` | Execute a skill |
| POST | `/api/skills/create` | Create a new skill from SKILL.md |
| DELETE | `/api/skills/{skill_name}` | Delete a skill |

**Example — Execute a skill:**

```bash
curl -X POST http://localhost:8000/api/skills/summarize/execute \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user1", "input_text": "Long text to summarize..."}'
```

**Example — Create a skill:**

```bash
curl -X POST http://localhost:8000/api/skills/create \
  -H "Content-Type: application/json" \
  -d '{
    "name": "translate",
    "description": "Translate text between languages",
    "triggers": ["translate", "翻译", "翻訳"],
    "content": "# Translate\n\nTranslate the given text to the target language specified by the user."
  }'
```

### Cron Scheduler

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/cron/job` | Create a cron job |
| GET | `/api/cron/jobs` | List all jobs |
| DELETE | `/api/cron/job/{job_id}` | Delete a job |
| POST | `/api/cron/job/{job_id}/pause` | Pause a job |
| POST | `/api/cron/job/{job_id}/resume` | Resume a job |

**Example — Create a daily morning greeting:**

```bash
curl -X POST http://localhost:8000/api/cron/job \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user1",
    "job_type": "recurring",
    "cron_expr": "0 9 * * *",
    "action_type": "proactive_check",
    "description": "Daily morning greeting"
  }'
```

### Sandbox

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/sandbox/status` | Check sandbox availability |
| POST | `/api/sandbox/run` | Execute code |
| POST | `/api/sandbox/jupyter` | Execute Jupyter notebook cell |

**Example — Run Python code:**

```bash
curl -X POST http://localhost:8000/api/sandbox/run \
  -H "Content-Type: application/json" \
  -d '{
    "code": "print(sum(range(1, 101)))",
    "language": "python"
  }'
```

### Workspace

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/workspace/status` | Workspace status |
| GET | `/api/workspace/files/{filename}` | Read workspace file |
| PUT | `/api/workspace/files/{filename}` | Write workspace file |
| GET | `/api/workspace/system-prompt` | View current system prompt |

### Admin & Evaluation

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/health` | Health check |
| POST | `/api/admin/rebuild-index` | Rebuild BM25/vector index |
| GET | `/api/stats/{user_id}` | Memory statistics |
| POST | `/api/admin/forgetting/prune/{user_id}` | Trigger forgetting prune |
| GET | `/api/admin/forgetting/scores/{user_id}` | View forgetting scores |
| POST | `/api/foresight/generate/{user_id}` | Generate foresight memories |
| GET | `/api/foresight/list/{user_id}` | List foresight memories |
| POST | `/api/eval/retrieval` | Retrieval evaluation |
| POST | `/api/eval/forgetting` | Forgetting evaluation |
| POST | `/api/eval/inhibition` | Inhibition evaluation |
| POST | `/api/eval/quality` | Memory quality evaluation |
| POST | `/api/eval/longmemeval` | LongMemEval benchmark |

---

## Skill System

Skills follow the [OpenClaw](https://github.com/OpenClaw)-compatible `SKILL.md` format with YAML frontmatter + Markdown body.

### SKILL.md Format

```yaml
---
name: summarize
description: When user asks to summarize text or provide a TL;DR
triggers: [summarize, tldr, 摘要, 总结, 概括]
level: 1
---

# Summarize Skill

You are a summarization assistant. When the user provides text to summarize:

1. Identify the key points
2. Produce a concise summary (3-5 sentences)
3. Preserve important numbers, names, and dates

## Output Format

Return a structured summary with:
- **Main Topic**: One sentence
- **Key Points**: Bullet list
- **Conclusion**: One sentence
```

### Built-in Skills

| Skill | Triggers | Description |
|-------|----------|-------------|
| `summarize` | summarize, tldr, 摘要, 总结 | Text summarization |
| `code-analyze` | review, analyze, 找bug, 安全 | Code review and analysis |
| `data-query` | statistics, 统计, 计算, 数据 | Data analysis and queries |

### Skill Lifecycle

1. **Trigger** — LLM detects a trigger word in the user's message during chat
2. **Tool Call** — LLM emits a `use_skill` tool call with the skill name and input
3. **Execution** — `SkillExecutor` loads the SKILL.md, injects it as LLM context, and runs
4. **Emergence** — When the system detects recurring patterns, it auto-creates new skills via the `skill_manage` tool

### Creating Custom Skills

**Option 1: Via API**

```bash
curl -X POST http://localhost:8000/api/skills/create \
  -H "Content-Type: application/json" \
  -d '{
    "name": "translate",
    "description": "Translate text between languages",
    "triggers": ["translate", "翻译", "翻訳"],
    "content": "# Translate\n\nTranslate the given text to the target language."
  }'
```

**Option 2: Via SKILL.md file**

Create a directory under `backend/skills/` with a `SKILL.md` file:

```
backend/skills/translate/SKILL.md
```

Skills are automatically loaded on server startup.

---

## Sandbox (Code Execution)

Powered by [SandboxFusion](https://github.com/bytedance/SandboxFusion) for Docker-isolated code execution.

### Setup

```bash
# Pull and start SandboxFusion Docker container
docker run -d --rm --privileged -p 8080:8080 \
  --name sandbox-fusion \
  volcengine/sandbox-fusion:server-20250609 make run-online

# Enable in .env
SANDBOX_ENABLED=true
```

### Security

- Dangerous patterns are blocked: `os.system`, `subprocess`, `rm -rf /`, `__import__`, etc.
- Code length and timeout limits are enforced
- Only whitelisted languages are allowed (`SANDBOX_ALLOWED_LANGUAGES`)

### Usage in Chat

When the sandbox is enabled, the LLM can automatically execute code during conversations:

```
User: "Can you calculate the Fibonacci sequence up to 100?"
→ LLM calls execute_code tool → sandbox runs Python → result returned to LLM → response to user
```

---

## Evaluation

The system supports evaluation via [LongMemEval](https://github.com/zhao-ht/LongMemEval) across 6 task types:

| Task Type | Description |
|-----------|-------------|
| Single-Session User | Recall user attributes from one session |
| Single-Session Assist | Answer questions using session context |
| Single-Session Preference | Track user preferences |
| Knowledge Update | Resolve conflicting/updated information |
| Temporal Reasoning | Time-based memory queries |
| Multi-Session | Cross-session memory association |

### Run Evaluation

```bash
cd backend
python scripts/run_longmemeval.py
```

Or use the API:

```bash
curl -X POST http://localhost:8000/api/eval/longmemeval \
  -H "Content-Type: application/json" \
  -d '{"benchmark_path": "/path/to/LongMemEval", "max_sessions": 10}'
```

---

## Project Structure

```
memory-module/
├── backend/
│   ├── app.py                    # FastAPI application (59 endpoints)
│   ├── memory_engine.py          # Core memory orchestration
│   ├── companion_chat.py         # Chat system with tool use & SSE
│   ├── companion.py              # Emotion analysis & companion scheduler
│   ├── config.py                 # Configuration (env-based)
│   ├── context_engine.py         # Stack/Heap context management
│   ├── ingestion_pipeline.py     # Unified memory ingestion pipeline
│   ├── memory_policy.py          # LLM-driven extraction & dedup
│   ├── models.py                 # Pydantic data models
│   ├── persona_engine.py         # Persona management
│   ├── proactive_decision.py     # LLM-driven proactive decision engine
│   ├── proactive_scheduler.py    # Cron-based scheduling system
│   ├── retrieval.py              # BM25, Reranker, RRF, Agentic, Foresight
│   ├── sandbox_service.py        # SandboxFusion integration
│   ├── skill_executor.py         # LLM-driven skill execution
│   ├── skill_system.py           # SKILL.md loader & matcher
│   ├── tool_registry.py          # Dynamic tool registration
│   ├── fusion/
│   │   ├── cam_graph.py          # Hierarchical graph (Louvain + Prune-and-Grow)
│   │   ├── cognee_enhancements.py # Time-aware search, fact augmentation
│   │   ├── context_fencing.py    # Cross-topic isolation
│   │   ├── extraction_scheduler.py # Extraction scheduling
│   │   ├── forgetting_engine.py  # 4 forgetting curves
│   │   ├── graph_retriever.py    # BFS graph expansion
│   │   ├── memory_types.py       # 8 memory type definitions
│   │   ├── profile_engine.py     # User profile management
│   │   ├── security.py           # Prompt injection detection
│   │   ├── skill_engine.py       # Legacy skill engine
│   │   ├── text_utils.py         # Tokenization & entity normalization
│   │   └── vector_anchored_fusion.py # VAF fusion algorithm
│   ├── services/
│   │   ├── repository.py         # SQLite CRUD operations
│   │   ├── retrieval_service.py  # Multi-signal retrieval orchestration
│   │   └── extraction_service.py # Fact extraction service
│   ├── skills/
│   │   ├── summarize/SKILL.md    # Built-in: text summarization
│   │   ├── code-analyze/SKILL.md # Built-in: code analysis
│   │   └── data-query/SKILL.md   # Built-in: data analysis
│   ├── evaluation/               # Evaluation modules
│   ├── scripts/                  # LongMemEval loader & runner
│   ├── .env.example              # Configuration template
│   └── requirements.txt          # Python dependencies
├── frontend/
│   └── index.html                # Chat UI
├── workspace/                    # System prompt files (IDENTITY, RULES, etc.)
├── data/                         # Runtime data (gitignored)
├── docs/                         # Documentation
├── .gitignore
├── docker-compose.yml
├── start.sh                      # Quick start script
├── stop.sh                       # Stop script
└── README.md
```

---

## Troubleshooting

### Server won't start

- **Missing API keys**: Ensure `OPENAI_API_KEY`, `EMBEDDING_API_KEY` are set in `backend/.env`
- **Port in use**: Change `PORT` in `.env` or kill the process using port 8000
- **Import errors**: Run `pip install -r backend/requirements.txt` to install all dependencies

### Embedding errors

- **Model not found**: Verify `EMBEDDING_MODEL` matches a model available at your `EMBEDDING_ENDPOINT`
- **Dimension mismatch**: Ensure `EMBEDDING_DIMENSIONS` matches the model's output dimensions (BGE-M3: 1024)

### Sandbox not working

- **Docker not running**: Start Docker Desktop and run the SandboxFusion container
- **Connection refused**: Check `SANDBOX_ENDPOINT` matches the container's published port
- **Timeout**: Increase `SANDBOX_TIMEOUT` for long-running code

### Memory search returns poor results

- **Too few memories**: The system needs enough memories to build meaningful indices
- **Reranker not configured**: Add `RERANKER_API_KEY` to improve retrieval quality
- **BM25 parameters**: Tune `BM25_K1` and `BM25_B` for your use case

### Skills not triggering

- Skills are triggered by the LLM when it detects trigger words in conversation
- Ensure the skill's trigger words are listed in the system prompt (happens automatically on startup)
- Check `/api/skills` to verify skills are loaded
