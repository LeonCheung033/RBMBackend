# C2 数字人前端 — 后端 API 接口规范

> 本文档定义了 C2 长期记忆模块后端的全部接口。
> 设计原则：**前端只管发消息和渲染，后端自动处理一切**（记忆提取、画像更新、情感分析全部后端自动完成）。
> 参考项目：[AIRI (moeru-ai)](https://github.com/moeru-ai/airi)

---

## 〇、服务地址

| 环境 | 地址 | 说明 |
|------|------|------|
| 本机 | `http://127.0.0.1:8000` | 开发调试 |
| 局域网 | `http://10.71.185.92:8000` | 同网段前端可访问 |
| 局域网 | `http://10.4.35.154:8000` | 备用网段 |
| Swagger UI | `http://127.0.0.1:8000/docs` | 在线 API 文档 |
| OpenAPI JSON | `http://127.0.0.1:8000/openapi.json` | 机器可读规范 |

> 服务绑定 `0.0.0.0:8000`，局域网内前端团队可直接通过 IP 访问。

---

## 一、架构总览

```
┌──────────────────────────────────────────────────────────────┐
│                     数字人前端 (Vue/React)                     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐ │
│  │ Live2D   │  │ ASR 录音 │  │ TTS 播放 │  │  聊天 UI     │ │
│  │ 表情控制 │  │ 语音识别 │  │ 语音合成 │  │  消息列表    │ │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘ │
│       │             │             │                │          │
│  ┌────┴─────────────┴─────────────┴────────────────┴───────┐ │
│  │              前端 API Client (axios/fetch)               │ │
│  └────────────────────────┬────────────────────────────────┘ │
└───────────────────────────┼──────────────────────────────────┘
                            │ REST + SSE
┌───────────────────────────┼──────────────────────────────────┐
│                     C2 后端 (FastAPI)                         │
│  ┌────────────────────────┴────────────────────────────────┐ │
│  │              前端接口层 (Frontend API)                    │ │
│  │  /api/chat/expressive  /api/chat/voice                   │ │
│  │  /api/companion/state  /api/companion/events             │ │
│  │  /api/chat/history     /api/memory/events                │ │
│  └──────────────────────────┬──────────────────────────────┘ │
│                             │ 后端自动处理                    │
│  ┌──────────────────────────┴──────────────────────────────┐ │
│  │              内部引擎层 (Internal Engines)                │ │
│  │  记忆自动提取 → 画像自动更新 → 情感自动分析 → 遗忘自动裁剪│ │
│  └─────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

### 核心设计原则

1. **前端零感知记忆系统** — 前端不需要调用任何记忆管理接口，对话时后端自动提取记忆
2. **对话即入口** — 前端只需要调用对话接口，后端自动完成：记忆提取 → 画像更新 → 情感分析 → 遗忘裁剪
3. **SSE 通知** — 后端通过 SSE 流主动通知前端"我记住了什么"，前端只用于展示，不需要任何回调操作

### 通信协议

| 协议 | 用途 | 说明 |
|------|------|------|
| **REST (JSON)** | 对话、查询 | 请求-响应模式 |
| **SSE (text/event-stream)** | 对话流式输出 + 事件推送 | 后端 → 前端单向推送 |

### 通用响应格式

成功：
```json
{
  "success": true,
  "data": { ... }
}
```

错误：
```json
{
  "success": false,
  "error": "错误描述",
  "detail": "详细错误信息"
}
```

---

## 二、接口分类总览

### 🟢 前端接口（14个）— 前端团队使用

| # | 接口 | 方法 | 分类 | 说明 |
|---|------|------|------|------|
| 1 | `/api/chat/expressive` | POST | 对话 | ⭐ **核心** — 发消息，SSE 流式返回文本+情感+记忆提取通知 |
| 2 | `/api/chat/voice` | POST | 对话 | 语音对话 — 上传音频，SSE 流式返回 |
| 3 | `/api/chat/history/{user_id}` | GET | 对话 | 获取对话历史 |
| 4 | `/api/chat/reset/{user_id}` | POST | 对话 | 重置对话会话 |
| 5 | `/api/chat/new-topic` | POST | 对话 | 开启新话题 |
| 6 | `/api/chat/stats/{user_id}` | GET | 对话 | 对话统计 |
| 7 | `/api/companion/state/{user_id}` | GET | 数字人 | 数字人状态（初始化用） |
| 8 | `/api/companion/events/{user_id}` | GET | 数字人 | 主动关怀 SSE 长连接 |
| 9 | `/api/companion/proactive-check/{user_id}` | POST | 数字人 | 触发主动关怀检查 |
| 10 | `/api/memory/events/{user_id}` | GET | 记忆通知 | 记忆变化通知 SSE 长连接 |
| 11 | `/api/stats/{user_id}` | GET | 展示 | 记忆统计 |
| 12 | `/api/graph/data` | POST | 展示 | 知识图谱数据 |
| 13 | `/api/profile/{user_id}` | GET | 展示 | 用户画像（只读） |
| 14 | `/api/health` | GET | 基础 | 健康检查 |

### 🔴 后端内部接口（17个）— 前端不要调用

| # | 接口 | 方法 | 说明 |
|---|------|------|------|
| 1 | `/api/memory/add` | POST | 记忆由对话自动提取，前端无需手动添加 |
| 2 | `/api/memory/add-multimodal` | POST | 多模态记忆由后端内部处理 |
| 3 | `/api/memory/search` | POST | 检索由对话引擎自动调用 |
| 4 | `/api/memory/all/{user_id}` | GET | 仅管理后台使用 |
| 5 | `/api/memory/{memory_id}` | DELETE | 遗忘由后端自动裁剪 |
| 6 | `/api/memory/consolidate` | POST | 整合由后端自动触发 |
| 7 | `/api/memory/chat` | POST | 对话记忆提取已集成到 chat_expressive |
| 8 | `/api/memory/types` | GET | 配置查询，仅内部使用 |
| 9 | `/api/profile/update/{user_id}` | POST | 画像由记忆提取自动更新 |
| 10 | `/api/emotion/analyze` | POST | 情感分析已集成到 chat_expressive |
| 11 | `/api/companion/suggest/{user_id}` | GET | 已被 companion/state 和 proactive-check 替代 |
| 12 | `/api/skill/create` | POST | 技能由后端自动创建 |
| 13 | `/api/skill/list/{user_id}` | GET | 仅管理后台使用 |
| 14 | `/api/skill/search` | GET | 检索由对话引擎自动调用 |
| 15 | `/api/foresight/generate/{user_id}` | POST | 前瞻由后端自动生成 |
| 16 | `/api/foresight/list/{user_id}` | GET | 仅管理后台使用 |
| 17 | `/api/admin/*`, `/api/eval/*` | ALL | 管理和评估接口，仅运维/测试使用 |

---

## 三、🟢 前端接口详细定义

### 3.1 发送消息 (SSE 流式) ⭐⭐⭐

**这是前端唯一需要调用的对话接口。** 后端自动完成：记忆检索 → LLM 生成 → 情感分析 → 记忆提取 → 画像更新。

```
POST /api/chat/expressive
Content-Type: application/json
```

**请求体：**
```json
{
  "message": "今天好累啊",
  "user_id": "user_123",
  "include_emotion": true
}
```

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| message | string | ✅ | - | 用户消息文本 |
| user_id | string | ❌ | "default_user" | 用户唯一标识 |
| include_emotion | boolean | ❌ | true | 是否在流中包含情感事件 |

**SSE 流式响应：**

```
data: {"type": "emotion", "valence": -0.3, "arousal": 0.4, "emotion_label": "sadness", "confidence": 0.85}
data: {"type": "token", "text": "你"}
data: {"type": "token", "text": "今天"}
data: {"type": "token", "text": "辛苦了"}
data: {"type": "emotion", "valence": 0.2, "arousal": 0.3, "emotion_label": "trust", "confidence": 0.7}
data: {"type": "token", "text": "要不要休息一下？"}
data: {"type": "memory_extracted", "count": 1, "memories": [{"id": "mem_abc", "content": "用户今天感到很累", "layer": "episodic", "importance": 0.7}]}
data: {"type": "done", "user_id": "user_123", "memory_extracted": 1, "turn_count": 5}
```

**SSE 事件类型：**

| 事件类型 | 说明 | 前端处理 |
|----------|------|----------|
| `emotion` | 情感状态更新 | 立即切换 Live2D 表情 |
| `token` | 增量文本 token | 逐字渲染聊天气泡 + 送入 TTS |
| `memory_extracted` | 后端自动提取了记忆 | 可选：显示"我记住了"提示 |
| `done` | 流结束 | 关闭连接，更新状态 |
| `error` | 错误 | 显示错误提示 |

**emotion 事件字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| valence | float | 情感效价 [-1, 1]，-1=消极，1=积极 |
| arousal | float | 唤醒度 [0, 1]，0=平静，1=激动 |
| emotion_label | string | joy/sadness/anger/fear/surprise/disgust/trust/anticipation/neutral |
| confidence | float | 置信度 [0, 1] |

**memory_extracted 事件字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| count | int | 提取的记忆数量 |
| memories | array | 提取的记忆列表 |
| memories[].id | string | 记忆 ID |
| memories[].content | string | 记忆内容（截断到80字） |
| memories[].layer | string | episodic/semantic/foresight |
| memories[].importance | float | 重要性 [0, 1] |

> **关键点**：`memory_extracted` 是**通知性质**的，前端不需要做任何回调。后端已经自动完成了记忆存储和画像更新。

---

### 3.2 语音对话 (SSE 流式)

```
POST /api/chat/voice
Content-Type: multipart/form-data
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| audio | File | ✅ | 用户语音文件 (WAV/MP3/WebM) |
| user_id | string | ❌ | 用户ID (默认 "default_user") |

**SSE 流式响应：** 与 `/api/chat/expressive` 完全相同，额外在最前面多一个 `transcription` 事件：

```
data: {"type": "transcription", "text": "今天好累啊"}
data: {"type": "emotion", ...}
data: {"type": "token", ...}
...
```

> 后端自动完成 ASR 转录 → 对话 → 记忆提取全流程。

---

### 3.3 获取对话历史

```
GET /api/chat/history/{user_id}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "messages": [
      {"role": "user", "content": "你好"},
      {"role": "assistant", "content": "你好呀！今天怎么样？"}
    ],
    "stats": {
      "turn_counter": 5,
      "total_memories": 12,
      "profile_items": 3,
      "total_skills": 1
    }
  }
}
```

---

### 3.4 重置对话会话

```
POST /api/chat/reset/{user_id}
```

**响应：**
```json
{
  "success": true,
  "message": "Session reset for user_123"
}
```

> 重置时后端自动总结当前会话，并触发记忆提取。

---

### 3.5 开启新话题

```
POST /api/chat/new-topic
Content-Type: application/json
```

**请求体：**
```json
{
  "user_id": "user_123",
  "topic": "聊聊工作"
}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "previous_summary": "用户聊了最近的旅行计划...",
    "new_topic": "聊聊工作"
  }
}
```

---

### 3.6 对话统计

```
GET /api/chat/stats/{user_id}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "turn_counter": 15,
    "total_memories": 23,
    "profile_items": 8,
    "total_skills": 2
  }
}
```

---

### 3.7 数字人状态查询 ⭐⭐

**前端页面加载时调用此接口**，初始化数字人的表情和状态。

```
GET /api/companion/state/{user_id}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "user_id": "user_123",
    "emotion": {
      "valence": 0.3,
      "arousal": 0.2,
      "emotion_label": "trust",
      "confidence": 0.8
    },
    "profile_summary": "积极向上，喜欢户外运动和音乐",
    "recent_topics": ["工作压力", "吉他学习"],
    "pending_foresights": 3,
    "memory_count": 45,
    "last_interaction": "2026-04-22T10:30:00",
    "suggested_action": {
      "scenario": "evening_companion",
      "message": "今天辛苦了，要不要聊聊天放松一下？",
      "confidence": 0.75
    }
  }
}
```

| 字段 | 类型 | 说明 |
|------|------|------|
| emotion | object | 当前情感状态（基于最近记忆分析） |
| profile_summary | string | 用户画像摘要 |
| recent_topics | string[] | 近期话题（最多3个） |
| pending_foresights | int | 待处理前瞻预测数 |
| memory_count | int | 总记忆数 |
| last_interaction | string | 最后交互时间 |
| suggested_action | object\|null | 建议的主动关怀动作，null 表示无需主动关怀 |

---

### 3.8 主动关怀 SSE 长连接

前端建立此长连接，后端在合适时机推送主动关怀消息。

```
GET /api/companion/events/{user_id}
Accept: text/event-stream
```

**SSE 事件：**

```
data: {"type": "heartbeat", "timestamp": 1713762000}
data: {"type": "proactive", "scenario": "morning_greeting", "message": "早上好！今天有什么计划吗？", "emotion": {"valence": 0.5, "arousal": 0.3, "emotion_label": "joy", "confidence": 0.8}, "confidence": 0.7}
data: {"type": "heartbeat", "timestamp": 1713762030}
```

| 事件类型 | 说明 | 前端处理 |
|----------|------|----------|
| `heartbeat` | 心跳保活（30s间隔） | 忽略 |
| `proactive` | 主动关怀消息 | 触发数字人说话动画 + 切换表情 |

**proactive 事件字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| scenario | string | 场景：morning_greeting/evening_companion/exercise_check/study_reminder/emotional_support |
| message | string | 关怀消息文本 |
| emotion | object | 建议的表情情感 |
| confidence | float | 建议置信度 |

---

### 3.9 触发主动关怀检查

前端可定时调用（建议5分钟间隔），检查是否需要主动关怀。如果有，会同时推送到 SSE 长连接。

```
POST /api/companion/proactive-check/{user_id}
```

**响应（有建议时）：**
```json
{
  "success": true,
  "data": {
    "type": "proactive",
    "scenario": "evening_companion",
    "message": "今天辛苦了，要不要聊聊天放松一下？",
    "emotion": {"valence": 0.3, "arousal": 0.2, "emotion_label": "trust", "confidence": 0.7},
    "confidence": 0.8
  }
}
```

**响应（无建议时）：**
```json
{
  "success": true,
  "data": null,
  "message": "No proactive action needed"
}
```

---

### 3.10 记忆变化通知 SSE 长连接

前端可订阅此连接，实时获知后端自动提取了什么记忆。**纯通知性质，前端不需要任何回调操作。**

```
GET /api/memory/events/{user_id}
Accept: text/event-stream
```

**SSE 事件：**

```
data: {"type": "heartbeat", "timestamp": 1713762000}
data: {"type": "memory_added", "memory_id": "mem_abc123", "content": "用户喜欢爬山", "layer": "episodic"}
data: {"type": "heartbeat", "timestamp": 1713762030}
```

| 事件类型 | 说明 | 前端处理 |
|----------|------|----------|
| `heartbeat` | 心跳保活（30s间隔） | 忽略 |
| `memory_added` | 新记忆被自动提取 | 可选：更新记忆面板/图谱 |

> **注意**：对话过程中自动提取的记忆也会通过 `/api/chat/expressive` 的 `memory_extracted` 事件通知。此 SSE 连接是额外的订阅通道。

---

### 3.11 记忆统计

```
GET /api/stats/{user_id}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "total": 45,
    "by_layer": {"episodic": 20, "semantic": 15, "foresight": 5, "multimodal": 5},
    "by_type": {"episodic": 20, "atomic_fact": 10, "foresight": 5, "profile": 3, "skill": 2, "kv": 5},
    "user_id": "user_123"
  }
}
```

---

### 3.12 知识图谱数据

```
POST /api/graph/data
Content-Type: application/json
```

**请求体：**
```json
{"user_id": "user_123", "limit": 200}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "nodes": [{"id": "n1", "label": "吉他", "layer": "semantic", "color": "#95E1D3", "size": 15}],
    "edges": [{"source": "n1", "target": "n2", "label": "相关爱好", "weight": 0.6}]
  }
}
```

> **前端集成要点**：使用 D3.js / vis.js / Cytoscape 渲染力导向图。

---

### 3.13 用户画像（只读）

```
GET /api/profile/{user_id}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "user_id": "user_123",
    "explicit_info": [
      {
        "item_type": "explicit_info",
        "category": "兴趣爱好",
        "description": "喜欢爬山和吉他",
        "evidence": ["用户提到周末去爬山"],
        "sources": ["mem_abc123"]
      }
    ],
    "implicit_traits": [
      {
        "item_type": "implicit_traits",
        "trait_name": "积极向上",
        "basis": "经常分享学习进展",
        "description": "用户性格积极"
      }
    ],
    "last_updated": "2026-04-22T10:30:00"
  }
}
```

---

### 3.14 健康检查

```
GET /api/health
```

**响应：**
```json
{
  "status": "ok",
  "module": "C2 Long-term Memory (Fusion)",
  "version": "2.0.0"
}
```

---

## 四、🔴 后端内部接口详细定义

> 以下接口前端**不应调用**，但保留完整文档供后端开发参考。

### 4.1 添加记忆

```
POST /api/memory/add
Content-Type: application/json
```

**请求体：**
```json
{
  "content": "用户喜欢周末去爬山",
  "user_id": "user_123",
  "layer": "episodic",
  "metadata": {"source": "chat", "importance": 0.8}
}
```

| 字段 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| content | string | ✅ | - | 记忆内容 |
| user_id | string | ❌ | "default_user" | 用户ID |
| layer | string | ❌ | "episodic" | episodic/semantic/multimodal/foresight |
| metadata | object | ❌ | null | 元数据 |

**响应：**
```json
{
  "success": true,
  "data": {
    "id": "mem_abc123",
    "content": "用户喜欢周末去爬山",
    "layer": "episodic",
    "user_id": "user_123",
    "created_at": "2026-04-22T10:30:00",
    "memory_type": "episodic",
    "importance": 0.8,
    "forgetting_score": 0.0
  }
}
```

> ⚠️ 此接口已集成到 `chat_expressive` 的自动记忆提取流程，前端无需手动调用。

---

### 4.2 搜索记忆

```
POST /api/memory/search
Content-Type: application/json
```

**请求体：**
```json
{
  "query": "用户喜欢什么运动",
  "user_id": "user_123",
  "limit": 10,
  "layer": null
}
```

**响应：**
```json
{
  "success": true,
  "data": [
    {
      "id": "mem_abc123",
      "content": "用户喜欢周末去爬山",
      "layer": "episodic",
      "score": 0.92,
      "memory_type": "episodic",
      "created_at": "2026-04-22T10:30:00",
      "forgetting_score": 0.05
    }
  ]
}
```

> ⚠️ 检索由对话引擎自动调用，前端无需手动调用。

---

### 4.3 获取所有记忆

```
GET /api/memory/all/{user_id}
```

**响应：** 返回该用户的所有记忆列表。

---

### 4.4 删除记忆

```
DELETE /api/memory/{memory_id}
```

**响应：**
```json
{
  "success": true,
  "message": "Memory deleted"
}
```

> ⚠️ 遗忘由后端自动裁剪，前端无需手动删除。

---

### 4.5 记忆整合

```
POST /api/memory/consolidate
Content-Type: application/json
```

**请求体：**
```json
{
  "user_id": "user_123",
  "strategy": "merge_similar"
}
```

---

### 4.6 批量对话记忆提取

```
POST /api/memory/chat
Content-Type: application/json
```

**请求体：**
```json
{
  "messages": [
    {"role": "user", "content": "我最近在学吉他"},
    {"role": "assistant", "content": "学吉他很棒！学了多久了？"}
  ],
  "user_id": "user_123"
}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "extracted_count": 1,
    "memories": [
      {"id": "mem_xyz789", "content": "用户最近在学吉他", "layer": "episodic"}
    ]
  }
}
```

> ⚠️ 此功能已集成到 `chat_expressive`，对话结束后自动触发。

---

### 4.7 添加多模态记忆

```
POST /api/memory/add-multimodal
Content-Type: multipart/form-data
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| content | string | ✅ | 文本内容 |
| user_id | string | ❌ | 用户ID |
| file | File | ❌ | 附件文件 |

---

### 4.8 获取记忆类型配置

```
GET /api/memory/types
```

---

### 4.9 更新用户画像

```
POST /api/profile/update/{user_id}
Content-Type: application/json
```

**请求体：**
```json
{
  "episode": "用户今天说最近在准备考试，压力比较大"
}
```

> ⚠️ 画像由记忆提取自动更新，前端无需手动调用。

---

### 4.10 情感分析

```
POST /api/emotion/analyze
Content-Type: application/json
```

**请求体：**
```json
{
  "text": "今天好开心啊！"
}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "valence": 0.8,
    "arousal": 0.6,
    "emotion_label": "joy",
    "confidence": 0.9
  }
}
```

> ⚠️ 情感分析已集成到 `chat_expressive` 的 SSE 流中，前端无需单独调用。

---

### 4.11 主动关怀建议（旧版）

```
GET /api/companion/suggest/{user_id}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "scenario": "evening_companion",
    "message_template": "今天辛苦了，{comfort}",
    "user_id": "user_123",
    "confidence": 0.8
  }
}
```

> ⚠️ 已被 `companion/state` 和 `proactive-check` 替代，保留兼容。

---

### 4.12 技能系统

```
GET  /api/skill/list/{user_id}          — 获取技能列表
POST /api/skill/create                   — 创建技能
GET  /api/skill/search?user_id=...&query=...&top_k=3  — 搜索技能
```

**创建技能请求体：**
```json
{
  "user_id": "user_123",
  "task_intent": "安慰用户",
  "approach": "先共情再建议",
  "quality_score": 0.85,
  "key_insight": "用户需要被倾听而不是被说教"
}
```

> ⚠️ 技能由后端自动创建和管理。

---

### 4.13 前瞻记忆

```
POST /api/foresight/generate/{user_id}   — 生成前瞻预测
GET  /api/foresight/list/{user_id}        — 获取前瞻列表
```

**前瞻列表响应：**
```json
{
  "success": true,
  "data": [
    {
      "id": "mem_foresight_1",
      "content": "用户周末可能想去爬山，可以提前询问天气情况",
      "metadata": {
        "reason": "用户多次提到喜欢周末爬山",
        "trigger_scenario": "周五下午",
        "confidence": 0.7,
        "source": "foresight"
      },
      "created_at": "2026-04-22T10:30:00"
    }
  ]
}
```

> ⚠️ 前瞻由后端自动生成。

---

### 4.14 管理接口

```
GET  /api/admin/forgetting/scores/{user_id}   — 遗忘分数查询
POST /api/admin/forgetting/prune/{user_id}     — 遗忘裁剪
POST /api/admin/rebuild-index                  — 重建索引
```

---

### 4.15 评估接口

```
POST /api/eval/retrieval    — 检索评估
POST /api/eval/forgetting   — 遗忘评估
POST /api/eval/quality      — 记忆质量评估
```

---

## 五、Live2D 表情映射协议

后端输出的 `emotion_label` 与前端 Live2D 表情的映射关系：

| 后端 emotion_label | valence | arousal | Live2D Expression | Live2D Motion | 口型幅度 |
|--------------------|---------|---------|-------------------|---------------|----------|
| joy | > 0.3 | any | happy | Happy | 1.0 |
| sadness | < -0.3 | < 0.5 | sad | Sad | 0.6 |
| anger | < -0.3 | > 0.5 | angry | Angry | 1.2 |
| surprise | any | > 0.7 | surprised | Surprise | 1.0 |
| fear | < -0.3 | > 0.5 | awkward | Awkward | 0.7 |
| trust | > 0.3 | < 0.5 | happy (soft) | Idle | 0.8 |
| anticipation | > 0 | < 0.5 | curious | Curious | 0.9 |
| disgust | < -0.3 | any | awkward | Awkward | 0.5 |
| neutral | [-0.3, 0.3] | < 0.3 | (默认) | Idle | 0.8 |

### 表情过渡规则

1. **过渡时间**：表情切换应有 300-500ms 的平滑过渡
2. **持续时间**：表情至少保持 2 秒，除非新情感覆盖
3. **回归默认**：对话结束后 5 秒回归 Idle 表情
4. **叠加规则**：说话时口型动画优先级高于表情中的嘴部参数

---

## 六、前端数据流设计

### 6.1 用户主动对话流程（唯一入口）

```
用户输入文本/语音
    │
    ▼
┌──────────────────────────────────────────────────────┐
│ POST /api/chat/expressive  或  POST /api/chat/voice  │
│                    (SSE 流式响应)                      │
│                                                       │
│  emotion事件 ───────────────► 切换 Live2D 表情         │
│                                                       │
│  token事件 ─────────────────► 逐字渲染气泡 → TTS → 口型│
│                                                       │
│  memory_extracted事件 ──────► 可选：显示"我记住了"提示  │
│                                                       │
│  done事件 ──────────────────► 关闭连接                 │
│                                                       │
│  后端自动完成（前端无需关心）：                          │
│  ✓ 记忆检索 → 注入 LLM 上下文                          │
│  ✓ 情感分析 → 输出 emotion 事件                        │
│  ✓ 记忆提取 → 存储到记忆引擎 → 更新用户画像             │
│  ✓ 遗忘裁剪 → 自动淘汰过期记忆                         │
└──────────────────────────────────────────────────────┘
```

### 6.2 主动关怀流程

```
┌──────────────────────────────────────────────────┐
│ GET /api/companion/events/{user_id} (SSE 长连接)  │
│                                                   │
│  proactive事件 ──► 触发数字人说话动画 + 切换表情    │
│                                                   │
│  前端定时调用 POST /api/companion/proactive-check  │
│  触发后端检查，有建议时推送到 SSE                    │
└──────────────────────────────────────────────────┘
```

### 6.3 口型同步方案

```
TTS 音频播放 → Web Audio API (AnalyserNode)
    → 实时计算音量 (frequencyBinCount)
    → 映射到 mouthOpen 参数 [0, 1]
    → Live2D 模型口型更新
```

---

## 七、前端推荐技术栈

| 模块 | 推荐方案 | 说明 |
|------|----------|------|
| 框架 | Vue 3 + Vite / React | 均可 |
| 状态管理 | Pinia / Zustand | 均可 |
| Live2D | pixi-live2d-display | 成熟方案 |
| 3D 模型 | Three.js + VRM | 如需 3D 数字人 |
| TTS | 浏览器 Speech API / 云 TTS | 前端自行处理 |
| ASR | 浏览器 Web Speech API / 云 ASR | 前端自行处理 |
| 图谱 | D3.js / vis.js | 力导向图 |
| SSE | eventsource-parser | 处理 SSE 流 |

---

## 八、接口优先级与实现路线

### P0 — 核心对话（必须先实现）

| 接口 | 状态 | 说明 |
|------|------|------|
| `POST /api/chat/expressive` | ✅ 已实现 | 核心：对话+情感+记忆提取一体化 |
| `GET /api/companion/state/{user_id}` | ✅ 已实现 | 数字人初始化 |

### P1 — 数字人交互（第二阶段）

| 接口 | 状态 | 说明 |
|------|------|------|
| `GET /api/companion/events/{user_id}` | ✅ 已实现 | 主动关怀 SSE |
| `POST /api/companion/proactive-check/{user_id}` | ✅ 已实现 | 触发主动关怀 |
| `POST /api/chat/voice` | ✅ 已实现 | 语音对话 |

### P2 — 可视化（第三阶段）

| 接口 | 状态 | 说明 |
|------|------|------|
| `GET /api/memory/events/{user_id}` | ✅ 已实现 | 记忆变化通知 |
| `POST /api/graph/data` | ✅ 已有 | 图谱数据 |
| `GET /api/stats/{user_id}` | ✅ 已有 | 统计数据 |
| `GET /api/profile/{user_id}` | ✅ 已有 | 用户画像 |

---

## 九、SSE 连接管理示例

```javascript
class ChatSSEClient {
  constructor(baseUrl) {
    this.baseUrl = baseUrl;
    this.controller = null;
  }

  async sendMessage(message, userId, callbacks) {
    this.controller = new AbortController();

    const response = await fetch(`${this.baseUrl}/api/chat/expressive`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, user_id: userId, include_emotion: true }),
      signal: this.controller.signal,
    });

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        try {
          const event = JSON.parse(line.slice(6));
          switch (event.type) {
            case 'emotion':
              callbacks.onEmotion?.(event);
              break;
            case 'token':
              callbacks.onToken?.(event.text);
              break;
            case 'memory_extracted':
              callbacks.onMemoryExtracted?.(event);
              break;
            case 'transcription':
              callbacks.onTranscription?.(event.text);
              break;
            case 'done':
              callbacks.onDone?.(event);
              break;
            case 'error':
              callbacks.onError?.(event.error);
              break;
          }
        } catch (e) {}
      }
    }
  }

  abort() {
    this.controller?.abort();
  }
}
```

---

## 十、CORS 与安全

当前后端已配置 CORS 允许所有来源：
```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
```

生产环境建议：
1. `allow_origins` 改为前端域名白名单
2. `user_id` 应从 JWT token 中提取，而非由前端传入
3. 敏感接口（admin/eval）应加鉴权中间件

---

## 附录 A：AIRI 架构对照表

| AIRI 概念 | C2 对应 | 说明 |
|-----------|---------|------|
| server-sdk Client (WebSocket) | SSE 长连接 | AIRI 用 WS，我们用 SSE 更轻量 |
| CharacterOrchestrator | CompanionScheduler + proactive-check | 主动关怀调度 |
| spark:notify 事件 | proactive SSE 事件 | 主动推送 |
| useChatOrchestratorStore | /api/chat/expressive | 聊天编排 |
| useSpeechStore | 前端自行处理 TTS | 后端不负责 TTS |
| useHearingStore | POST /api/chat/voice | 后端提供 ASR 入口 |
| useExpressionStore | emotion_label → Live2D 映射 | 后端输出情感，前端映射表情 |
| ContextPort (ingest) | context_engine (自动) | 上下文注入全自动 |
| memory-pgvector | memory_engine (自动) | 记忆存储与检索全自动 |

## 附录 B：完整接口清单（按路径排序）

| # | 方法 | 路径 | 分类 |
|---|------|------|------|
| 1 | GET | /api/health | 🟢 基础 |
| 2 | POST | /api/chat | 🟢 对话（旧版，建议用 expressive） |
| 3 | POST | /api/chat/expressive | 🟢 对话（核心） |
| 4 | POST | /api/chat/voice | 🟢 对话（语音） |
| 5 | GET | /api/chat/history/{user_id} | 🟢 对话 |
| 6 | POST | /api/chat/reset/{user_id} | 🟢 对话 |
| 7 | POST | /api/chat/new-topic | 🟢 对话 |
| 8 | GET | /api/chat/stats/{user_id} | 🟢 对话 |
| 9 | GET | /api/companion/state/{user_id} | 🟢 数字人 |
| 10 | GET | /api/companion/events/{user_id} | 🟢 数字人 |
| 11 | POST | /api/companion/proactive-check/{user_id} | 🟢 数字人 |
| 12 | GET | /api/companion/suggest/{user_id} | 🔴 旧版 |
| 13 | GET | /api/memory/events/{user_id} | 🟢 记忆通知 |
| 14 | POST | /api/memory/add | 🔴 内部 |
| 15 | POST | /api/memory/add-multimodal | 🔴 内部 |
| 16 | POST | /api/memory/search | 🔴 内部 |
| 17 | GET | /api/memory/all/{user_id} | 🔴 内部 |
| 18 | DELETE | /api/memory/{memory_id} | 🔴 内部 |
| 19 | POST | /api/memory/consolidate | 🔴 内部 |
| 20 | POST | /api/memory/chat | 🔴 内部 |
| 21 | GET | /api/memory/types | 🔴 内部 |
| 22 | POST | /api/emotion/analyze | 🔴 内部 |
| 23 | GET | /api/profile/{user_id} | 🟢 展示 |
| 24 | POST | /api/profile/update/{user_id} | 🔴 内部 |
| 25 | GET | /api/stats/{user_id} | 🟢 展示 |
| 26 | POST | /api/graph/data | 🟢 展示 |
| 27 | POST | /api/foresight/generate/{user_id} | 🔴 内部 |
| 28 | GET | /api/foresight/list/{user_id} | 🔴 内部 |
| 29 | POST | /api/skill/create | 🔴 内部 |
| 30 | GET | /api/skill/list/{user_id} | 🔴 内部 |
| 31 | GET | /api/skill/search | 🔴 内部 |
| 32 | GET | /api/admin/forgetting/scores/{user_id} | 🔴 管理 |
| 33 | POST | /api/admin/forgetting/prune/{user_id} | 🔴 管理 |
| 34 | POST | /api/admin/rebuild-index | 🔴 管理 |
| 35 | POST | /api/eval/retrieval | 🔴 评估 |
| 36 | POST | /api/eval/forgetting | 🔴 评估 |
| 37 | POST | /api/eval/quality | 🔴 评估 |
