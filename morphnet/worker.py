"""MorphNet client worker: claims training jobs from the web server and runs them locally."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.problems import Problem, ProblemSet
from morphnet.store import save_json

__all__ = ["Worker"]

_RUN_FILES = ("meta.json", "champions.json", "emergent.json", "problems.json", "best.json", "config.json")


def _problem_set_from_list(problems: list[dict]) -> ProblemSet:
    ps = ProblemSet()
    for d in problems:
        ps.add(Problem.from_dict(d))
    return ps


class Worker:
    def __init__(self, server: str, token: str | None, workdir: Path, poll: float = 5.0, once: bool = False, log=print):
        self.server = server.rstrip("/")
        self.token = token
        self.workdir = Path(workdir)
        self.poll = poll
        self.once = once
        self.log = log

    def _request(self, method: str, path: str, data: dict | None = None, timeout: float = 120.0):
        url = self.server + path
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.token:
            headers["X-Token"] = self.token
        body = json.dumps(data, ensure_ascii=False).encode() if data is not None else None
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        last_err = None
        for attempt in range(2):
            resp = None
            try:
                resp = urllib.request.urlopen(req, timeout=timeout)
                return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                try:
                    with exc:
                        txt = exc.read().decode("utf-8")
                except Exception:
                    txt = ""
                raise RuntimeError(f"HTTP {exc.code}: {txt}") from exc
            except Exception as exc:
                last_err = exc
                if attempt == 0:
                    time.sleep(0.5)
                    continue
                raise RuntimeError(f"{method} {path} failed: {last_err}") from last_err
            finally:
                if resp is not None:
                    resp.close()

    def _pending_jobs(self):
        return self._request("GET", "/api/jobs?status=pending")

    def _claim(self, job_id: str):
        return self._request("POST", f"/api/jobs/{job_id}/claim", {"worker": "morphnet-worker"})

    def _complete(self, job_id: str, ok: bool, generation: int | None = None, error: str | None = None):
        payload: dict = {"ok": ok, "error": error}
        if generation is not None:
            payload["generation"] = generation
        return self._request("POST", f"/api/jobs/{job_id}/complete", payload)

    def _upload_files(self, run_id: str, run_dir: Path):
        files = {}
        for name in _RUN_FILES:
            path = run_dir / name
            if path.exists():
                with path.open("r", encoding="utf-8") as f:
                    files[name] = json.load(f)
        return self._request("POST", f"/api/runs/{run_id}/files", {"files": files})

    def run_once(self) -> bool:
        jobs = self._pending_jobs()
        if not jobs:
            self.log("no pending jobs")
            return False
        job = jobs[0]
        job_id = job["id"]
        run_id = job["run_id"]
        self.log(f"claiming job {job_id} for run {run_id}")
        try:
            claimed = self._claim(job_id)
        except RuntimeError as exc:
            self.log(f"claim failed: {exc}")
            return False
        run = claimed.get("run", {})
        if not run.get("config"):
            err = "run not found on server"
            self.log(f"job {job_id} failed: {err}")
            try:
                self._complete(job_id, False, error=err)
            except Exception:
                pass
            return False
        run_dir = self.workdir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        for name in _RUN_FILES:
            data = run.get(name[:-5])
            if data is not None:
                save_json(run_dir / name, data)
        config_dict = run.get("config") or {}
        params = job.get("params", {})
        overrides = {
            "generations": int(params.get("generations", config_dict.get("generations", 1))),
            "population": int(params.get("population", config_dict.get("population", 60))),
            "speed": float(params.get("speed", config_dict.get("speed", 1.0))),
            "max_iters": int(params.get("max_iters", config_dict.get("max_iters", 3))),
        }
        config_dict = {**config_dict, **overrides}
        config_dict["out_dir"] = str(run_dir)
        cfg = Config.from_dict(config_dict)
        ps = _problem_set_from_list(run.get("problems") or [])
        generation = None
        try:
            trainer = Trainer(problems=ps, cfg=cfg, out_dir=run_dir, resume=True)
            result = trainer.run(progress_cb=lambda s: None)
            generation = result.generation
            self._upload_files(run_id, run_dir)
            self._complete(job_id, True, generation=generation)
            self.log(f"job {job_id} completed at generation {generation}")
            return True
        except Exception as exc:
            err = str(exc)
            self.log(f"job {job_id} failed: {err}")
            try:
                self._complete(job_id, False, generation=generation, error=err)
            except Exception:
                pass
            return False

    def loop(self, stop=None) -> None:
        while True:
            try:
                self.run_once()
            except Exception as exc:
                self.log(f"worker error: {exc}")
            if self.once or (stop is not None and stop()):
                break
            slept = 0.0
            while slept < self.poll:
                time.sleep(0.25)
                slept += 0.25
                if stop is not None and stop():
                    return
