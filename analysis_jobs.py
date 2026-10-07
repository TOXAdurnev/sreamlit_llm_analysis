"""Thread-safe background execution for long table analyses.

Workers never call Streamlit APIs. The UI polls immutable snapshots and can
request cooperative cancellation while completed rows remain in checkpoints.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from llm_pipeline.runner import AnalysisCancelled


logger = logging.getLogger(__name__)
_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="table-analysis")
_JOBS: dict[str, "_AnalysisJob"] = {}
_JOBS_LOCK = threading.Lock()
_TERMINAL = {"completed", "stopped", "failed"}


@dataclass
class _AnalysisJob:
    job_id: str
    worker: Callable[[Callable[[int, int], None], Callable[[], bool]], Any]
    total: int
    status: str = "queued"
    completed: int = 0
    error: BaseException | None = None
    result: Any = None
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "job_id": self.job_id,
                "status": self.status,
                "completed": self.completed,
                "total": self.total,
                "error_type": type(self.error).__name__ if self.error else "",
                "error_message": str(self.error) if self.error else "",
                "started_at": self.started_at,
                "finished_at": self.finished_at,
            }

    def report_progress(self, completed: int, total: int) -> None:
        with self.lock:
            self.completed = max(self.completed, int(completed))
            if total:
                self.total = max(self.total, int(total))
        if self.cancel_event.is_set():
            raise AnalysisCancelled("Анализ остановлен пользователем.")

    def request_stop(self) -> bool:
        with self.lock:
            if self.status in _TERMINAL:
                return False
            self.status = "stopping"
            self.cancel_event.set()
            return True

    def run(self) -> None:
        with self.lock:
            if self.cancel_event.is_set():
                self.status = "stopped"
                self.finished_at = time.time()
                return
            self.status = "running"
        try:
            result = self.worker(self.report_progress, self.cancel_event.is_set)
        except AnalysisCancelled:
            with self.lock:
                self.status = "stopped"
                self.finished_at = time.time()
        except BaseException as exc:  # keep the server alive and expose a safe UI summary
            logger.exception("Analysis job %s failed", self.job_id)
            with self.lock:
                self.error = exc
                self.status = "failed"
                self.finished_at = time.time()
        else:
            with self.lock:
                self.result = result
                self.status = "completed"
                self.finished_at = time.time()


def start_analysis_job(
    job_id: str,
    worker: Callable[[Callable[[int, int], None], Callable[[], bool]], Any],
    total: int,
) -> dict[str, Any]:
    """Start one job per project; terminal jobs may be replaced."""
    with _JOBS_LOCK:
        existing = _JOBS.get(job_id)
        if existing is not None and existing.snapshot()["status"] not in _TERMINAL:
            raise RuntimeError("Анализ этого проекта уже выполняется.")
        job = _AnalysisJob(job_id=job_id, worker=worker, total=max(int(total), 0))
        _JOBS[job_id] = job
        _EXECUTOR.submit(job.run)
    return job.snapshot()


def analysis_job_snapshot(job_id: str | None) -> dict[str, Any] | None:
    if not job_id:
        return None
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    return job.snapshot() if job is not None else None


def request_analysis_stop(job_id: str | None) -> bool:
    if not job_id:
        return False
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    return job.request_stop() if job is not None else False


def analysis_job_result(job_id: str | None) -> Any:
    if not job_id:
        return None
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return None
    with job.lock:
        return job.result


def analysis_job_error(job_id: str | None) -> BaseException | None:
    if not job_id:
        return None
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return None
    with job.lock:
        return job.error


def forget_analysis_job(job_id: str | None) -> None:
    if not job_id:
        return
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is not None and job.snapshot()["status"] in _TERMINAL:
            _JOBS.pop(job_id, None)
