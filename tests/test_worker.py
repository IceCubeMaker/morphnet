"""Tests for the MorphNet client worker."""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "web"))

import unittest

import server

logging.getLogger("morphnet.web").addHandler(logging.NullHandler())
logging.getLogger("morphnet.web").propagate = False
logging.getLogger("morphnet.web").setLevel(logging.CRITICAL)
from morphnet.engine import Trainer
from morphnet.evolve import Config
from morphnet.problems import Problem, ProblemSet
from morphnet.store import load_json
from morphnet.worker import Worker


def _make_run(data_dir, run_id="r1"):
    ps = ProblemSet([Problem.from_dict({"id": "ab", "input": "ab", "output": "ba"})])
    cfg = Config(population=10, generations=1, max_iters=2, seed=1)
    out = Path(data_dir) / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(ps, cfg, out_dir=out)
    trainer.run(progress_cb=lambda s: None)
    return run_id


class TestWorker(unittest.TestCase):
    def setUp(self):
        web_logger = logging.getLogger("morphnet.web")
        web_logger.handlers.clear()
        web_logger.addHandler(logging.NullHandler())
        web_logger.propagate = False
        web_logger.setLevel(logging.CRITICAL)
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "data"
        self.data_dir.mkdir()
        self.workdir = Path(self.tmp.name) / "worker"
        self.srv = server.create_server(self.data_dir, port=0)
        self.host, self.port = self.srv.server_address
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def test_worker_success(self):
        run_id = _make_run(self.data_dir, "run1")
        before_gen = load_json(self.data_dir / "runs" / run_id / "meta.json")["generation"]
        body = json.dumps({"run_id": run_id, "generations": 1, "population": 10, "speed": 1.0, "max_iters": 2}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/jobs", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            job = json.loads(r.read().decode("utf-8"))
        w = Worker(server=f"http://127.0.0.1:{self.port}", token=None, workdir=self.workdir, once=True, log=lambda x: None)
        self.assertTrue(w.run_once())
        after_gen = load_json(self.data_dir / "runs" / run_id / "meta.json")["generation"]
        self.assertGreater(after_gen, before_gen)
        done_dir = self.data_dir / "jobs" / "done"
        self.assertTrue(any(job["id"] == f.name[:-5] for f in done_dir.glob("*.json")))
        job_file = next(f for f in done_dir.glob("*.json") if f.name[:-5] == job["id"])
        saved = load_json(job_file)
        self.assertTrue(saved["ok"])

    def test_worker_failure_no_crash(self):
        body = json.dumps({"run_id": "missing", "generations": 1, "population": 10, "speed": 1.0, "max_iters": 2}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/jobs", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            job = json.loads(r.read().decode("utf-8"))
        w = Worker(server=f"http://127.0.0.1:{self.port}", token=None, workdir=self.workdir, once=True, log=lambda x: None)
        self.assertFalse(w.run_once())
        done_dir = self.data_dir / "jobs" / "done"
        job_file = next(f for f in done_dir.glob("*.json") if f.name[:-5] == job["id"])
        saved = load_json(job_file)
        self.assertFalse(saved["ok"])


if __name__ == "__main__":
    unittest.main()
