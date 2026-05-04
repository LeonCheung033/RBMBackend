# C2 Memory Module — API Specification v0.1

> 本文档定义 C2 对外接口契约，供 C3 (Proactivity), C4/C5 (Embodiment) 调用。
> 冻结于 Stage 1 (M3)，变更需团队评审。

## Base URL
`http://<memory-server>:8000`

## Core APIs

### 1. Write Memory
`POST /api/memory/add`

C3 决策后调用此接口存储需要记住的信息。

**Request:**
```json
{
  "content": "用户说他喜欢喝冰美式",
  "user_id": "user_001",
  "layer": "semantic",
  "metadata": {"source": "dialogue", "confidence": 0.9}
}
```

**Response:**
```json
{
  "success": true,
  "data": {
    "id": "a1b2c3d4e5f6",
    "content": "...",
    "layer": "semantic",
    "user_id": "user_001",
    "created_at": "2026-04-18T12:00:00"
  }
}
```

### 2. Search Memory (C3 主要调用接口)
`POST /api/memory/search`

C3 在决策"是否/何时/如何主动交互"时调用此接口获取上下文。

**Request:**
```json
{
  "query": "用户最近的情绪状态",
  "user_id": "user_001",
  "limit": 5,
  "layer": null
}
```

### 3. Get All (前端控制面板 + C5 affect continuity)
`GET /api/memory/all/{user_id}`

C5 (Huang) 可调用此接口获取用户长期情感状态，用于 affect continuity。

### 4. Delete (用户控制)
`DELETE /api/memory/{memory_id}`

### 5. Graph Data (可视化)
`POST /api/graph/data`

## State Tags (给 C4/C5 的记忆信号)

Memory 模块向 C4/C5 发出的状态信号格式:

```json
{
  "memory_state": {
    "familiarity": 0.8,
    "emotional_context": "positive",
    "last_interaction_gap": 3600,
    "preference_confidence": 0.9
  }
}
```

C4/C5 根据这些信号控制 Avatar 的行为（如熟悉度高则表现更亲近）。
