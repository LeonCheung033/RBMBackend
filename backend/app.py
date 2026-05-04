import os
import json
import time
import asyncio
from contextlib import asynccontextmanager
from typing import Optional, Dict, List
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from config import config
from models import (
    MemoryAddRequest, MemorySearchRequest, ConsolidateRequest,
    GraphDataRequest, MemoryLayer, ChatMemoryRequest,
)
from memory_engine import memory_engine
from companion import EmotionAnalyzer, CompanionScheduler
from companion_chat import companion_chat
from persona_engine import persona_engine
from proactive_scheduler import proactive_scheduler, ProactiveAction
from proactive_decision import proactive_decision_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    import asyncio
    import threading

    def _bg_init():
        try:
            loop = asyncio.new_event_loop()
            loop.run_until_complete(memory_engine.initialize())
            loop.close()
        except Exception as e:
            print(f"⚠️ Memory engine background init failed: {e}")

        try:
            from skill_system import skill_loader
            skill_loader.load_all()
            print(f"✅ Loaded {len(skill_loader.get_all_skills())} skills")
        except Exception as e:
            print(f"⚠️ Skill loader init failed: {e}")

    t = threading.Thread(target=_bg_init, daemon=True)
    t.start()
    t.join(timeout=30)

    async def _handle_proactive_action(action: ProactiveAction):
        user_id = action.metadata.get("user_id", "default_user")
        event = {
            "type": "proactive",
            "scenario": action.scenario,
            "message": action.message,
            "urgency": action.urgency,
            "channel": action.channel,
            "metadata": action.metadata,
        }
        _publish_companion_event(user_id, event)

    proactive_scheduler.set_action_handler(_handle_proactive_action)
    proactive_scheduler.start_background(interval_seconds=60)

    yield

    await proactive_scheduler.stop()


app = FastAPI(
    title="C2 Long-term Memory Module (Fusion)",
    description="Multi-layer memory system integrating Cognee/EverOS/MOOM/Hermes/StackAndHeap",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_companion_event_queues: Dict[str, List[asyncio.Queue]] = {}
_memory_event_queues: Dict[str, List[asyncio.Queue]] = {}


def _publish_companion_event(user_id: str, event: dict):
    for q in _companion_event_queues.get(user_id, []):
        q.put_nowait(event)


def _publish_memory_event(user_id: str, event: dict):
    for q in _memory_event_queues.get(user_id, []):
        q.put_nowait(event)


@app.post("/api/memory/add")
async def add_memory(req: MemoryAddRequest):
    try:
        item = await memory_engine.add_memory(
            content=req.content, user_id=req.user_id,
            layer=req.layer, metadata=req.metadata,
        )
        if item is None:
            return {"success": True, "data": None, "message": "记忆被去重策略跳过"}
        _publish_memory_event(req.user_id, {
            "type": "memory_added",
            "memory_id": item.id,
            "content": item.content[:100],
            "layer": item.layer.value,
        })
        return {"success": True, "data": item.model_dump()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/memory/add-multimodal")
async def add_multimodal_memory(
    content: str = Form(...),
    user_id: str = Form(default="default_user"),
    file: Optional[UploadFile] = File(default=None),
):
    try:
        file_info = ""
        if file:
            file_bytes = await file.read()
            file_info = f" [附件: {file.filename}, {len(file_bytes)} bytes, type: {file.content_type}]"
        full_content = content + file_info
        item = await memory_engine.add_memory(
            content=full_content, user_id=user_id,
            layer=MemoryLayer.MULTIMODAL if file else MemoryLayer.EPISODIC,
            metadata={"has_attachment": file is not None, "filename": file.filename if file else None},
        )
        return {"success": True, "data": item.model_dump()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/memory/search")
async def search_memory(req: MemorySearchRequest):
    try:
        results = await memory_engine.search_memory(
            query=req.query, user_id=req.user_id, limit=req.limit, layer=req.layer,
            use_agentic=False, use_cognee=False, use_graph=True,
        )
        return {"success": True, "data": [r.model_dump() for r in results]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/memory/all/{user_id}")
async def get_all_memories(user_id: str):
    try:
        memories = await memory_engine.get_all_memories(user_id)
        return {"success": True, "data": [m.model_dump() for m in memories], "total": len(memories)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/memory/{memory_id}")
async def delete_memory(memory_id: str):
    success = await memory_engine.delete_memory(memory_id)
    if not success:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"success": True, "message": f"Memory {memory_id} deleted"}


@app.post("/api/memory/consolidate")
async def consolidate_memory(req: ConsolidateRequest):
    try:
        result = await memory_engine.consolidate(req.user_id, req.strategy)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/session/end")
async def end_session(user_id: str = "default_user"):
    try:
        count = await context_engine.consolidate_session(user_id)
        context_engine.pop_frame(user_id)
        return {"success": True, "data": {"consolidated_messages": count}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/memory/chat")
async def process_chat_memory(req: ChatMemoryRequest):
    try:
        messages = [{"role": m.role, "content": m.content} for m in req.messages]
        added = await memory_engine.process_chat(messages, req.user_id)
        return {"success": True, "data": {"extracted_count": len(added), "memories": [m.model_dump() for m in added]}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/memory/types")
async def get_memory_types():
    from fusion.memory_types import MEMORY_TYPE_CONFIG
    return {"success": True, "data": {mt.value: cfg for mt, cfg in MEMORY_TYPE_CONFIG.items()}}


@app.post("/api/graph/data")
async def get_graph_data(req: GraphDataRequest):
    try:
        graph = await memory_engine.get_graph_data(req.user_id, req.limit)
        return {"success": True, "data": graph.model_dump()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health():
    return {"status": "ok", "module": "C2 Long-term Memory (Fusion)", "version": "2.0.0"}


@app.post("/api/admin/rebuild-index")
async def rebuild_index(user_id: str = None):
    try:
        await memory_engine.rebuild_fact_index(user_id=user_id)
        return {"success": True, "message": f"Fact index rebuilt for user={user_id or 'all'}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats/{user_id}")
async def get_stats(user_id: str):
    memories = await memory_engine.get_all_memories(user_id)
    layer_counts = {}
    type_counts = {}
    for m in memories:
        layer_counts[m.layer.value] = layer_counts.get(m.layer.value, 0) + 1
        mt = m.memory_type or m.layer.value
        type_counts[mt] = type_counts.get(mt, 0) + 1
    return {"success": True, "data": {"total": len(memories), "by_layer": layer_counts, "by_type": type_counts, "user_id": user_id}}


@app.post("/api/admin/forgetting/prune/{user_id}")
async def prune_memories(user_id: str):
    try:
        result = await memory_engine.prune_memories(user_id)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/admin/forgetting/scores/{user_id}")
async def get_forgetting_scores(user_id: str):
    try:
        scores = memory_engine.get_forgetting_scores(user_id)
        return {"success": True, "data": scores}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/foresight/generate/{user_id}")
async def generate_foresights(user_id: str):
    try:
        memories = await memory_engine.get_all_memories(user_id)
        if memory_engine._foresight_gen:
            foresights = await memory_engine._foresight_gen.generate_foresights(memories, user_id)
            added = []
            for f in foresights:
                item = await memory_engine.add_memory(
                    content=f["content"], user_id=user_id, layer=MemoryLayer.FORESIGHT,
                    metadata={"reason": f.get("reason", ""), "trigger_scenario": f.get("trigger_scenario", ""),
                              "confidence": f.get("confidence", 0.5), "source": "foresight"},
                    skip_dedup=True, memory_type="foresight",
                )
                if item:
                    added.append(item)
            return {"success": True, "data": {"generated": len(foresights), "added": len(added)}}
        return {"success": True, "data": {"generated": 0, "added": 0}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/foresight/list/{user_id}")
async def list_foresights(user_id: str):
    try:
        memories = await memory_engine.get_all_memories(user_id)
        foresights = [m for m in memories if m.layer == MemoryLayer.FORESIGHT]
        return {"success": True, "data": [{"id": m.id, "content": m.content, "metadata": m.metadata, "created_at": m.created_at} for m in foresights]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/profile/{user_id}")
async def get_profile(user_id: str):
    try:
        profile = memory_engine.get_profile(user_id)
        if profile is None:
            return {"success": True, "data": None, "message": "No profile yet"}
        return {"success": True, "data": profile}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/profile/update/{user_id}")
async def update_profile(user_id: str, request: dict = None):
    try:
        episode = (request or {}).get("episode", "")
        if not episode:
            return {"success": False, "error": "episode field required"}
        result = await memory_engine.update_profile(user_id, episode)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/skill/list/{user_id}")
async def list_skills(user_id: str):
    try:
        skills = memory_engine.get_all_skills(user_id)
        return {"success": True, "data": skills}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/skill/create")
async def create_skill(request: dict = None):
    try:
        user_id = (request or {}).get("user_id", "default_user")
        task_intent = (request or {}).get("task_intent", "")
        approach = (request or {}).get("approach", "")
        quality_score = float((request or {}).get("quality_score", 0.0))
        key_insight = (request or {}).get("key_insight", "")
        if not task_intent:
            return {"success": False, "error": "task_intent required"}
        result = await memory_engine.create_skill(user_id, task_intent, approach, quality_score, key_insight)
        return {"success": True, "data": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/skill/search")
async def search_skills(user_id: str = "default_user", query: str = "", top_k: int = 3):
    try:
        skills = memory_engine.search_skills(query, user_id, top_k)
        return {"success": True, "data": skills}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat")
async def chat(raw_request: Request):
    try:
        body = await raw_request.json()
        message = body.get("message", "")
        user_id = body.get("user_id", "default_user")
        stream = body.get("stream", True)
        if not message:
            return {"success": False, "error": "message field required"}
        result = await companion_chat.chat(message, user_id=user_id, stream=stream)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/chat/history/{user_id}")
async def chat_history(user_id: str):
    try:
        history = await companion_chat.get_session_history(user_id)
        stats = await companion_chat.get_session_stats(user_id)
        return {"success": True, "data": {"messages": history, "stats": stats}}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/reset/{user_id}")
async def chat_reset(user_id: str):
    try:
        await companion_chat.reset_session(user_id)
        return {"success": True, "message": f"Session reset for {user_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/new-topic")
async def chat_new_topic(request: dict = None):
    try:
        user_id = (request or {}).get("user_id", "default_user")
        topic = (request or {}).get("topic", "")
        result = await companion_chat.new_topic(user_id, topic)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/chat/stats/{user_id}")
async def chat_stats(user_id: str):
    try:
        stats = await companion_chat.get_session_stats(user_id)
        return {"success": True, "data": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/chat/context-viz/{user_id}")
async def chat_context_viz(user_id: str):
    try:
        from context_engine import context_engine
        data = context_engine.get_visualization_data(user_id)
        return {"success": True, "data": data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


_emotion_analyzer: Optional[EmotionAnalyzer] = None
_companion_scheduler: Optional[CompanionScheduler] = None


def _get_companion_modules():
    global _emotion_analyzer, _companion_scheduler
    if _emotion_analyzer is None:
        from openai import OpenAI
        client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL)
        _emotion_analyzer = EmotionAnalyzer(client)
        _companion_scheduler = CompanionScheduler(client)
    return _emotion_analyzer, _companion_scheduler


@app.post("/api/emotion/analyze")
async def analyze_emotion(request: dict = None):
    text = (request or {}).get("text", "")
    if not text:
        return {"success": False, "error": "text field required in JSON body"}
    analyzer, _ = _get_companion_modules()
    result = await analyzer.analyze(text)
    return {"success": True, "data": {"valence": result.valence, "arousal": result.arousal, "emotion_label": result.emotion_label, "confidence": result.confidence}}


@app.get("/api/companion/suggest/{user_id}")
async def companion_suggest(user_id: str):
    analyzer, scheduler = _get_companion_modules()
    profile_dict = memory_engine.get_profile(user_id)
    recent_emotions = []
    memories = await memory_engine.get_all_memories(user_id)
    for m in memories[-5:]:
        if m.layer == MemoryLayer.EPISODIC:
            result = await analyzer.analyze(m.content)
            recent_emotions.append(result)
    suggestion = await scheduler.should_interact(user_id, profile_dict, recent_emotions)
    if suggestion:
        return {"success": True, "data": suggestion}
    return {"success": True, "data": None, "message": "No interaction suggested at this time"}


@app.post("/api/chat/expressive")
async def chat_expressive(raw_request: Request):
    try:
        body = await raw_request.json()
        message = body.get("message", "")
        user_id = body.get("user_id", "default_user")
        include_emotion = body.get("include_emotion", True)
        if not message:
            return {"success": False, "error": "message field required"}
        result = await companion_chat.chat_expressive(
            message, user_id=user_id, include_emotion=include_emotion,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/chat/voice")
async def chat_voice(
    audio: UploadFile = File(...),
    user_id: str = Form(default="default_user"),
):
    try:
        audio_bytes = await audio.read()
        result = await companion_chat.chat_voice(
            audio_bytes, filename=audio.filename or "audio.wav", user_id=user_id,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/companion/events/{user_id}")
async def companion_events(user_id: str):
    from fastapi.responses import StreamingResponse

    queue = asyncio.Queue()
    if user_id not in _companion_event_queues:
        _companion_event_queues[user_id] = []
    _companion_event_queues[user_id].append(queue)

    async def generate():
        try:
            data = json.dumps({"type": "heartbeat", "timestamp": int(time.time())}, ensure_ascii=False)
            yield f"data: {data}\n\n"

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)
                    data = json.dumps(event, ensure_ascii=False)
                    yield f"data: {data}\n\n"
                except asyncio.TimeoutError:
                    data = json.dumps({"type": "heartbeat", "timestamp": int(time.time())}, ensure_ascii=False)
                    yield f"data: {data}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if user_id in _companion_event_queues:
                _companion_event_queues[user_id] = [
                    q for q in _companion_event_queues[user_id] if q is not queue
                ]

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/companion/state/{user_id}")
async def companion_state(user_id: str):
    try:
        analyzer, scheduler = _get_companion_modules()

        profile_dict = memory_engine.get_profile(user_id)

        memories = await memory_engine.get_all_memories(user_id)

        recent_emotions = []
        for m in memories[-5:]:
            if m.layer == MemoryLayer.EPISODIC:
                result = await analyzer.analyze(m.content)
                recent_emotions.append(result)

        current_emotion = recent_emotions[-1] if recent_emotions else None

        suggestion = await scheduler.should_interact(user_id, profile_dict, recent_emotions)

        profile_summary = ""
        if profile_dict:
            items = profile_dict.get("explicit_info", [])[:3]
            profile_summary = "，".join(item.get("description", "") for item in items if item.get("description"))

        recent_topics = []
        for m in memories[-10:]:
            if m.layer == MemoryLayer.EPISODIC and m.content:
                topic_text = m.content[:20]
                if topic_text not in recent_topics:
                    recent_topics.append(topic_text)
                if len(recent_topics) >= 3:
                    break

        foresight_count = sum(1 for m in memories if m.layer == MemoryLayer.FORESIGHT)

        last_interaction = ""
        if memories:
            last_interaction = memories[-1].created_at

        state = {
            "user_id": user_id,
            "emotion": {
                "valence": current_emotion.valence,
                "arousal": current_emotion.arousal,
                "emotion_label": current_emotion.emotion_label,
                "confidence": current_emotion.confidence,
            } if current_emotion else {
                "valence": 0.0,
                "arousal": 0.0,
                "emotion_label": "neutral",
                "confidence": 0.0,
            },
            "profile_summary": profile_summary,
            "recent_topics": recent_topics,
            "pending_foresights": foresight_count,
            "memory_count": len(memories),
            "last_interaction": last_interaction,
            "suggested_action": suggestion,
        }

        return {"success": True, "data": state}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/companion/proactive-check/{user_id}")
async def companion_proactive_check(user_id: str):
    try:
        context = await proactive_decision_engine.build_context(user_id, memory_engine)
        action = await proactive_decision_engine.decide(context)

        if action:
            event = {
                "type": "proactive",
                "scenario": action.scenario,
                "message": action.message,
                "urgency": action.urgency,
                "channel": action.channel,
                "metadata": action.metadata,
            }
            _publish_companion_event(user_id, event)
            return {"success": True, "data": event}

        return {"success": True, "data": None, "message": "No proactive action needed"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/memory/events/{user_id}")
async def memory_events(user_id: str):
    from fastapi.responses import StreamingResponse

    queue = asyncio.Queue()
    if user_id not in _memory_event_queues:
        _memory_event_queues[user_id] = []
    _memory_event_queues[user_id].append(queue)

    async def generate():
        try:
            data = json.dumps({"type": "heartbeat", "timestamp": int(time.time())}, ensure_ascii=False)
            yield f"data: {data}\n\n"

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=30.0)
                    data = json.dumps(event, ensure_ascii=False)
                    yield f"data: {data}\n\n"
                except asyncio.TimeoutError:
                    data = json.dumps({"type": "heartbeat", "timestamp": int(time.time())}, ensure_ascii=False)
                    yield f"data: {data}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            if user_id in _memory_event_queues:
                _memory_event_queues[user_id] = [
                    q for q in _memory_event_queues[user_id] if q is not queue
                ]

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.post("/api/cron/job")
async def create_cron_job(request: dict = None):
    try:
        req = request or {}
        prompt = req.get("prompt", "")
        schedule = req.get("schedule", "")
        name = req.get("name")
        repeat = req.get("repeat")
        deliver = req.get("deliver", "sse")
        metadata = req.get("metadata", {})
        if not prompt or not schedule:
            return {"success": False, "error": "prompt and schedule required"}
        job = proactive_scheduler.create_job(
            prompt=prompt, schedule=schedule, name=name,
            repeat=repeat, deliver=deliver, metadata=metadata,
        )
        return {"success": True, "data": job.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/cron/jobs")
async def list_cron_jobs(include_disabled: bool = False):
    jobs = proactive_scheduler.list_jobs(include_disabled=include_disabled)
    return {"success": True, "data": [j.to_dict() for j in jobs]}


@app.delete("/api/cron/job/{job_id}")
async def delete_cron_job(job_id: str):
    removed = proactive_scheduler.remove_job(job_id)
    if removed:
        return {"success": True, "message": f"Job {job_id} removed"}
    raise HTTPException(status_code=404, detail="Job not found")


@app.post("/api/cron/job/{job_id}/pause")
async def pause_cron_job(job_id: str):
    job = proactive_scheduler.pause_job(job_id)
    if job:
        return {"success": True, "data": job.to_dict()}
    raise HTTPException(status_code=404, detail="Job not found")


@app.post("/api/cron/job/{job_id}/resume")
async def resume_cron_job(job_id: str):
    job = proactive_scheduler.resume_job(job_id)
    if job:
        return {"success": True, "data": job.to_dict()}
    raise HTTPException(status_code=404, detail="Job not found")


@app.get("/api/skills")
async def list_skills(user_id: str = ""):
    from skill_system import skill_loader
    skills = skill_loader.get_skills_for_user(user_id)
    return {"success": True, "data": [s.to_dict() for s in skills]}


@app.get("/api/skills/{skill_name}")
async def get_skill(skill_name: str):
    from skill_system import skill_loader
    skill = skill_loader.get_skill(skill_name)
    if not skill:
        raise HTTPException(status_code=404, detail=f"Skill '{skill_name}' not found")
    return {"success": True, "data": skill.to_dict()}


@app.post("/api/skills/{skill_name}/execute")
async def execute_skill(skill_name: str, request: dict = None):
    from skill_system import skill_loader
    from skill_executor import _ensure_skill_executor_client
    executor = _ensure_skill_executor_client()
    skill = skill_loader.get_skill(skill_name)
    if not skill:
        raise HTTPException(status_code=404, detail=f"Skill '{skill_name}' not found")
    try:
        req = request or {}
        result = await executor.execute(
            skill=skill,
            user_request=req.get("request", ""),
            context=req.get("context", ""),
            user_id=req.get("user_id", "default_user"),
        )
        return {
            "success": result.success,
            "data": {
                "output": result.output,
                "artifacts": result.artifacts,
                "error": result.error,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/skills/create")
async def create_skill(request: dict = None):
    from skill_system import skill_loader, SkillDefinition
    try:
        req = request or {}
        skill = SkillDefinition(
            name=req.get("name", ""),
            description=req.get("description", ""),
            body=req.get("body", ""),
            triggers=req.get("triggers", []),
            requires_env=req.get("requires_env", []),
            user_id=req.get("user_id", ""),
        )
        if not skill.name or not skill.body:
            return {"success": False, "error": "name and body required"}
        skill_loader.create_skill_from_definition(skill, user_id=skill.user_id)
        return {"success": True, "data": skill.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/skills/{skill_name}")
async def delete_skill(skill_name: str, user_id: str = ""):
    from skill_system import skill_loader
    removed = skill_loader.delete_skill(skill_name, user_id=user_id)
    if removed:
        return {"success": True, "message": f"Skill '{skill_name}' deleted"}
    raise HTTPException(status_code=404, detail="Skill not found")


@app.get("/api/sandbox/status")
async def sandbox_status():
    from sandbox_service import sandbox_service
    return {"success": True, "data": sandbox_service.get_status()}


@app.post("/api/sandbox/run")
async def sandbox_run_code(request: dict = None):
    from sandbox_service import sandbox_service
    if not sandbox_service.available:
        return {"success": False, "error": "Sandbox not available. Set SANDBOX_ENABLED=true and start SandboxFusion server."}
    try:
        req = request or {}
        code = req.get("code", "")
        language = req.get("language", "python")
        stdin = req.get("stdin")
        files = req.get("files")
        fetch_files = req.get("fetch_files")
        timeout = req.get("timeout")

        result = await sandbox_service.run_code(
            code=code, language=language, stdin=stdin,
            files=files, fetch_files=fetch_files, timeout=timeout,
        )
        return {
            "success": result.success,
            "data": {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "return_code": result.return_code,
                "execution_time": result.execution_time,
                "files": result.files,
                "error": result.error,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/sandbox/jupyter")
async def sandbox_run_jupyter(request: dict = None):
    from sandbox_service import sandbox_service
    if not sandbox_service.available:
        return {"success": False, "error": "Sandbox not available"}
    try:
        req = request or {}
        cells = req.get("cells", [])
        kernel = req.get("kernel", "python3")
        cell_timeout = req.get("cell_timeout", 0)
        total_timeout = req.get("total_timeout", 45)

        result = await sandbox_service.run_jupyter(
            cells=cells, kernel=kernel,
            cell_timeout=cell_timeout, total_timeout=total_timeout,
        )
        return {
            "success": result.success,
            "data": {
                "stdout": result.stdout,
                "stderr": result.stderr,
                "files": result.files,
                "error": result.error,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/workspace/status")
async def workspace_status():
    return {"success": True, "data": persona_engine.get_workspace_status()}


@app.get("/api/workspace/files/{filename}")
async def workspace_get_file(filename: str):
    wf = persona_engine.get_file(filename)
    if wf is None:
        raise HTTPException(status_code=400, detail=f"Invalid filename: {filename}")
    if wf.missing:
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    return {"success": True, "data": {"name": wf.name, "path": wf.path, "content": wf.content, "size": wf.size}}


@app.put("/api/workspace/files/{filename}")
async def workspace_update_file(filename: str, raw_request: Request):
    from persona_engine import VALID_FILENAMES
    if filename not in VALID_FILENAMES:
        raise HTTPException(status_code=400, detail=f"Invalid filename: {filename}")
    try:
        body = await raw_request.json()
        content = body.get("content", "")
        ok = persona_engine.update_file(filename, content)
        if ok:
            return {"success": True, "message": f"{filename} updated"}
        raise HTTPException(status_code=400, detail="Update failed")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/workspace/system-prompt")
async def workspace_system_prompt(user_id: str = "default_user"):
    prompt = persona_engine.build_system_prompt(user_id)
    sections = persona_engine.build_system_prompt_sections(user_id)
    return {
        "success": True,
        "data": {
            "full_prompt": prompt,
            "sections": sections,
            "token_estimate": len(prompt) // 2,
        },
    }


@app.post("/api/eval/retrieval")
async def eval_retrieval(raw_request: Request):
    body = await raw_request.json()
    user_id = body.get("user_id", "test_user")
    methods = body.get("methods", ["bm25_only", "hybrid_vaf", "hybrid_rrf", "agentic_full"])
    try:
        from evaluation.retrieval_eval import RetrievalEvaluator
        evaluator = RetrievalEvaluator(memory_engine)
        results = await evaluator.run_benchmark(user_id, methods)
        return {"success": True, "data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/eval/forgetting")
async def eval_forgetting(raw_request: Request):
    body = await raw_request.json()
    days = body.get("days", 180)
    memory_count = body.get("memory_count", 20)
    try:
        from evaluation.forgetting_eval import ForgettingEvaluator
        evaluator = ForgettingEvaluator()
        results = evaluator.compare_all_modes(days=days, memory_count=memory_count)
        return {"success": True, "data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/eval/inhibition")
async def eval_inhibition():
    try:
        from evaluation.forgetting_eval import ForgettingEvaluator
        evaluator = ForgettingEvaluator()
        results = evaluator.validate_competition_inhibition()
        return {"success": True, "data": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/eval/quality")
async def eval_quality(raw_request: Request):
    body = await raw_request.json()
    user_id = body.get("user_id", "test_user")
    try:
        from evaluation.memory_quality_eval import MemoryQualityEvaluator
        evaluator = MemoryQualityEvaluator(memory_engine)
        results = await evaluator.run_full_evaluation(user_id)
        return {"success": True, "data": results}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/eval/longmemeval")
async def eval_longmemeval(raw_request: Request):
    body = await raw_request.json()
    max_instances = body.get("max_instances", 20)
    top_k = body.get("top_k", 10)
    methods = body.get("methods", ["bm25_only", "hybrid_vaf", "agentic"])
    try:
        from scripts.longmemeval_loader import LongMemEvalLoader, LongMemEvalEvaluator
        loader = LongMemEvalLoader(memory_engine)
        load_result = await loader.load_dataset(max_instances=max_instances)
        evaluator = LongMemEvalEvaluator(memory_engine)
        eval_result = await evaluator.evaluate_dataset(
            max_instances=max_instances, top_k=top_k, methods=methods,
        )
        return {"success": True, "data": {"load": load_result, "eval": eval_result}}
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
if os.path.exists(data_dir):
    app.mount("/data", StaticFiles(directory=data_dir), name="data")


@app.get("/")
async def root():
    index_path = os.path.join(frontend_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Frontend not found. Visit /docs for API documentation."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.HOST, port=config.PORT)
