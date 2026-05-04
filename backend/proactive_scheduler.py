import asyncio
import json
import os
import re
import uuid
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Callable, Awaitable
from dataclasses import dataclass, field, asdict
from pathlib import Path

from config import config

logger = logging.getLogger(__name__)

SCHEDULE_DIR = os.path.join(config.DATA_DIR, "cron")
JOBS_FILE = os.path.join(SCHEDULE_DIR, "jobs.json")
OUTPUT_DIR = os.path.join(SCHEDULE_DIR, "output")


@dataclass
class ProactiveAction:
    scenario: str
    message: str
    urgency: float = 0.5
    channel: str = "sse"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CronJob:
    id: str = ""
    name: str = ""
    prompt: str = ""
    schedule: Dict[str, Any] = field(default_factory=dict)
    schedule_display: str = ""
    enabled: bool = True
    state: str = "scheduled"
    repeat: Dict[str, Any] = field(default_factory=lambda: {"times": None, "completed": 0})
    created_at: str = ""
    next_run_at: Optional[str] = None
    last_run_at: Optional[str] = None
    last_status: Optional[str] = None
    last_error: Optional[str] = None
    deliver: str = "sse"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CronJob":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _parse_duration(s: str) -> int:
    s = s.strip().lower()
    match = re.match(r'^(\d+)\s*(m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days)$', s)
    if not match:
        raise ValueError(f"Invalid duration: '{s}'. Use format like '30m', '2h', or '1d'")
    value = int(match.group(1))
    unit = match.group(2)[0]
    multipliers = {'m': 1, 'h': 60, 'd': 1440}
    return value * multipliers[unit]


def parse_schedule(schedule: str) -> Dict[str, Any]:
    schedule = schedule.strip()
    original = schedule
    schedule_lower = schedule.lower()

    if schedule_lower.startswith("every "):
        duration_str = schedule[6:].strip()
        minutes = _parse_duration(duration_str)
        return {"kind": "interval", "minutes": minutes, "display": f"every {minutes}m"}

    if 'T' in schedule or re.match(r'^\d{4}-\d{2}-\d{2}', schedule):
        try:
            dt = datetime.fromisoformat(schedule.replace('Z', '+00:00'))
            if dt.tzinfo is None:
                dt = dt.astimezone()
            return {"kind": "once", "run_at": dt.isoformat(), "display": f"once at {dt.strftime('%Y-%m-%d %H:%M')}"}
        except ValueError as e:
            raise ValueError(f"Invalid timestamp '{schedule}': {e}")

    try:
        minutes = _parse_duration(schedule)
        run_at = datetime.now() + timedelta(minutes=minutes)
        return {"kind": "once", "run_at": run_at.isoformat(), "display": f"once in {original}"}
    except ValueError:
        pass

    raise ValueError(f"Invalid schedule '{original}'. Use: '30m', 'every 2h', '2026-02-03T14:00'")


def compute_next_run(schedule: Dict[str, Any], last_run_at: Optional[str] = None) -> Optional[str]:
    now = datetime.now()

    if schedule["kind"] == "once":
        run_at = schedule.get("run_at")
        if not run_at:
            return None
        run_at_dt = datetime.fromisoformat(run_at)
        if last_run_at:
            return None
        if run_at_dt < now - timedelta(minutes=5):
            return None
        return run_at

    elif schedule["kind"] == "interval":
        minutes = schedule["minutes"]
        if last_run_at:
            last = datetime.fromisoformat(last_run_at)
            next_run = last + timedelta(minutes=minutes)
        else:
            next_run = now + timedelta(minutes=minutes)
        return next_run.isoformat()

    return None


class ProactiveScheduler:
    def __init__(self):
        self._jobs: Dict[str, CronJob] = {}
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._on_action: Optional[Callable[[ProactiveAction], Awaitable[None]]] = None
        self._ensure_dirs()
        self._load_jobs()

    def _ensure_dirs(self):
        os.makedirs(SCHEDULE_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def _load_jobs(self):
        if not os.path.exists(JOBS_FILE):
            return
        try:
            with open(JOBS_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            for jd in data.get("jobs", []):
                job = CronJob.from_dict(jd)
                self._jobs[job.id] = job
        except Exception as e:
            logger.error(f"Failed to load cron jobs: {e}")

    def _save_jobs(self):
        data = {
            "jobs": [j.to_dict() for j in self._jobs.values()],
            "updated_at": datetime.now().isoformat(),
        }
        tmp_path = JOBS_FILE + ".tmp"
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, JOBS_FILE)

    def set_action_handler(self, handler: Callable[[ProactiveAction], Awaitable[None]]):
        self._on_action = handler

    def create_job(
        self,
        prompt: str,
        schedule: str,
        name: Optional[str] = None,
        repeat: Optional[int] = None,
        deliver: str = "sse",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CronJob:
        parsed = parse_schedule(schedule)
        if repeat is not None and repeat <= 0:
            repeat = None
        if parsed["kind"] == "once" and repeat is None:
            repeat = 1

        job_id = uuid.uuid4().hex[:12]
        now = datetime.now().isoformat()
        job = CronJob(
            id=job_id,
            name=name or prompt[:50].strip(),
            prompt=prompt,
            schedule=parsed,
            schedule_display=parsed.get("display", schedule),
            repeat={"times": repeat, "completed": 0},
            created_at=now,
            next_run_at=compute_next_run(parsed),
            deliver=deliver,
            metadata=metadata or {},
        )
        self._jobs[job_id] = job
        self._save_jobs()
        return job

    def remove_job(self, job_id: str) -> bool:
        if job_id in self._jobs:
            del self._jobs[job_id]
            self._save_jobs()
            return True
        return False

    def pause_job(self, job_id: str) -> Optional[CronJob]:
        if job_id not in self._jobs:
            return None
        job = self._jobs[job_id]
        job.enabled = False
        job.state = "paused"
        self._save_jobs()
        return job

    def resume_job(self, job_id: str) -> Optional[CronJob]:
        if job_id not in self._jobs:
            return None
        job = self._jobs[job_id]
        job.enabled = True
        job.state = "scheduled"
        job.next_run_at = compute_next_run(job.schedule)
        self._save_jobs()
        return job

    def list_jobs(self, include_disabled: bool = False) -> List[CronJob]:
        jobs = list(self._jobs.values())
        if not include_disabled:
            jobs = [j for j in jobs if j.enabled]
        return jobs

    def get_due_jobs(self) -> List[CronJob]:
        now = datetime.now()
        due = []
        for job in self._jobs.values():
            if not job.enabled:
                continue
            if not job.next_run_at:
                continue
            try:
                next_run_dt = datetime.fromisoformat(job.next_run_at)
                if next_run_dt <= now:
                    due.append(job)
            except (ValueError, TypeError):
                continue
        return due

    async def _execute_job(self, job: CronJob):
        logger.info(f"Executing cron job '{job.name}' ({job.id})")
        try:
            action = ProactiveAction(
                scenario=job.metadata.get("scenario", "cron"),
                message=job.prompt,
                urgency=job.metadata.get("urgency", 0.5),
                channel=job.deliver,
                metadata={"job_id": job.id, "job_name": job.name},
            )
            if self._on_action:
                await self._on_action(action)

            job.last_run_at = datetime.now().isoformat()
            job.last_status = "ok"

            if job.repeat.get("times") is not None:
                job.repeat["completed"] = job.repeat.get("completed", 0) + 1
                if job.repeat["completed"] >= job.repeat["times"]:
                    job.enabled = False
                    job.state = "completed"
                    job.next_run_at = None
                else:
                    job.next_run_at = compute_next_run(job.schedule, job.last_run_at)
            else:
                job.next_run_at = compute_next_run(job.schedule, job.last_run_at)

        except Exception as e:
            job.last_status = "error"
            job.last_error = str(e)
            logger.error(f"Cron job '{job.name}' failed: {e}")

        self._save_jobs()

    async def _tick(self):
        due = self.get_due_jobs()
        for job in due:
            await self._execute_job(job)

    async def start(self, interval_seconds: int = 60):
        if self._running:
            return
        self._running = True
        logger.info(f"ProactiveScheduler started (tick interval: {interval_seconds}s)")

        while self._running:
            try:
                await self._tick()
            except Exception as e:
                logger.error(f"Scheduler tick error: {e}")
            await asyncio.sleep(interval_seconds)

    async def stop(self):
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
        logger.info("ProactiveScheduler stopped")

    def start_background(self, interval_seconds: int = 60):
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            self._task = loop.create_task(self.start(interval_seconds))
        else:
            self._task = asyncio.ensure_future(self.start(interval_seconds))


proactive_scheduler = ProactiveScheduler()
