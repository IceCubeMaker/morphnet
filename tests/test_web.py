"""Tests for the MorphNet web server."""
from __future__ import annotations

import json
import logging
import sys
import tempfile
import threading
import urllib.error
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


def _make_run(data_dir, run_id="r1"):
    ps = ProblemSet([Problem.from_dict({"id": "ab", "input": "ab", "output": "ba"})])
    cfg = Config(population=10, generations=1, max_iters=2, seed=1)
    out = Path(data_dir) / "runs" / run_id
    out.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(ps, cfg, out_dir=out)
    trainer.run(progress_cb=lambda s: None)
    return run_id


class TestServer(unittest.TestCase):
    def setUp(self):
        web_logger = logging.getLogger("morphnet.web")
        web_logger.handlers.clear()
        web_logger.addHandler(logging.NullHandler())
        web_logger.propagate = False
        web_logger.setLevel(logging.CRITICAL)
        self.tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.tmp.name) / "data"
        self.data_dir.mkdir()
        self.srv = server.create_server(self.data_dir, port=0)
        self.host, self.port = self.srv.server_address
        self.thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def request(self, method, path, data=None, token=None, parse=True):
        body = json.dumps(data).encode() if data is not None else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(self.url(path), data=body, headers=headers, method=method)
        if token:
            req.add_header("X-Token", token)
        try:
            with urllib.request.urlopen(req) as r:
                text = r.read().decode("utf-8")
                return r.status, (json.loads(text) if parse and text else text)
        except urllib.error.HTTPError as e:
            with e:
                text = e.read().decode("utf-8")
            try:
                return e.code, json.loads(text) if text else {}
            except Exception:
                return e.code, text

    def test_health(self):
        status, data = self.request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(data["ok"])
        self.assertEqual(data["version"], 1)

    def test_runs_crud(self):
        _make_run(self.data_dir, "run1")
        status, runs = self.request("GET", "/api/runs")
        self.assertEqual(status, 200)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["id"], "run1")

        status, detail = self.request("GET", "/api/runs/run1")
        self.assertEqual(status, 200)
        self.assertIn("meta", detail)
        self.assertIn("champions", detail)

        status, _ = self.request("DELETE", "/api/runs/run1")
        self.assertEqual(status, 200)
        status, runs = self.request("GET", "/api/runs")
        self.assertEqual(len(runs), 0)

    def test_problems(self):
        status, data = self.request("POST", "/api/problems/default.jsonl", {"input": "hello", "output": "hi"})
        self.assertEqual(status, 200)
        self.assertEqual(data["input"], "hello")
        self.request("POST", "/api/problems/default.jsonl", {"input": "ab", "output": "ba"})

        status, data = self.request("GET", "/api/problems")
        self.assertEqual(status, 200)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["count"], 2)

        status, data = self.request("GET", "/api/problems/default.jsonl")
        self.assertEqual(status, 200)
        self.assertEqual(len(data["problems"]), 2)

        pid = data["problems"][0]["id"]
        status, _ = self.request("DELETE", f"/api/problems/default.jsonl/{pid}")
        self.assertEqual(status, 200)
        status, data = self.request("GET", "/api/problems/default.jsonl")
        self.assertEqual(len(data["problems"]), 1)

    def test_job_lifecycle(self):
        _make_run(self.data_dir, "run1")
        status, job = self.request("POST", "/api/jobs", {"run_id": "run1", "generations": 1, "population": 10, "speed": 1.0, "max_iters": 2})
        self.assertEqual(status, 200)
        self.assertEqual(job["status"], "pending")
        jid = job["id"]

        status, claimed = self.request("POST", f"/api/jobs/{jid}/claim", {"worker": "test"})
        self.assertEqual(status, 200)
        self.assertEqual(claimed["job"]["status"], "claimed")
        self.assertIn("run", claimed)

        status, jobs = self.request("GET", "/api/jobs?status=pending")
        self.assertEqual(len(jobs), 0)

        status, done = self.request("POST", f"/api/jobs/{jid}/complete", {"ok": True, "generation": 2})
        self.assertEqual(status, 200)
        self.assertEqual(done["status"], "done")
        self.assertTrue(done["ok"])

    def test_claim_atomic(self):
        _make_run(self.data_dir, "run1")
        status, job = self.request("POST", "/api/jobs", {"run_id": "run1", "generations": 1, "population": 10, "speed": 1.0, "max_iters": 2})
        jid = job["id"]
        results = []

        def claim():
            try:
                s, _ = self.request("POST", f"/api/jobs/{jid}/claim", {"worker": "x"})
                results.append(s)
            except Exception:
                results.append(0)

        t1 = threading.Thread(target=claim)
        t2 = threading.Thread(target=claim)
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        self.assertEqual(sorted(results)[0], 200)
        self.assertIn(sorted(results)[1], (404, 409))

    def test_files_upload(self):
        _make_run(self.data_dir, "run1")
        status, _ = self.request("POST", "/api/runs/run1/files", {"files": {"bad.txt": {}}})
        self.assertEqual(status, 400)

        big = {"meta.json": {"x": "a" * (9 * 1024 * 1024)}}
        status, _ = self.request("POST", "/api/runs/run1/files", {"files": big})
        self.assertEqual(status, 400)

        status, data = self.request("POST", "/api/runs/run1/files", {"files": {"meta.json": {"version": 1}}})
        self.assertEqual(status, 200)
        self.assertIn("meta.json", data["written"])

    def test_chat(self):
        _make_run(self.data_dir, "run1")
        status, data = self.request("POST", "/api/chat", {"run_id": "run1", "input": "ab"})
        self.assertEqual(status, 200)
        self.assertIn("output", data)
        self.assertIn("iterations", data)

    def test_chat_trace_and_model_meta(self):
        _make_run(self.data_dir, "run1")
        status, data = self.request("POST", "/api/chat", {"run_id": "run1", "input": "ab"})
        self.assertEqual(status, 200)
        self.assertIn("trace", data)
        self.assertGreaterEqual(len(data["trace"]), 3)
        self.assertIn("model", data)
        self.assertIn("mean_score", data)
        self.assertIn("mean_acc", data)
        self.assertIn("elements", data)

    def test_chat_input_too_long(self):
        _make_run(self.data_dir, "run1")
        status, data = self.request("POST", "/api/chat", {"run_id": "run1", "input": "x" * 2001})
        self.assertEqual(status, 400)

    def test_run_detail_best_model(self):
        _make_run(self.data_dir, "run1")
        status, data = self.request("GET", "/api/runs/run1")
        self.assertEqual(status, 200)
        self.assertIn("best_model", data)
        self.assertIsNotNone(data["best_model"])
        self.assertIn("name", data["best_model"])
        self.assertIn("mean_score", data["best_model"])
        self.assertIn("per_problem", data["best_model"])

    def test_token_auth(self):
        self.srv.token = "secret"
        status, _ = self.request("GET", "/api/health")
        self.assertEqual(status, 401)
        status, _ = self.request("GET", "/api/health", token="secret")
        self.assertEqual(status, 200)
        status, _ = self.request("GET", "/", token="wrong", parse=False)
        self.assertEqual(status, 200)

    def test_path_traversal(self):
        status, _ = self.request("GET", "/static/../server.py")
        self.assertEqual(status, 403)


if __name__ == "__main__":
    unittest.main()
