"""MorphNet web server: serves the SPA, stores runs/problems/jobs, answers chat."""
from __future__ import annotations

import json, logging, os, shutil, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dataclasses import asdict

from morphnet.bestmodel import best_overall
from morphnet.model import Network
from morphnet.problems import problem_id
from morphnet.scoring import similarity
from morphnet.store import save_json

__all__ = ["create_server", "main"]
logger = logging.getLogger("morphnet.web")
_RUN_FILES = {"meta.json", "champions.json", "emergent.json", "problems.json", "best.json", "config.json"}
_MAX_BODY = 8 * 1024 * 1024
_CT = {".html": "text/html", ".js": "application/javascript", ".css": "text/css"}


def _load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _problem_path(data_dir, file):
    p = (data_dir / "problems" / file).resolve()
    return p if p.parent == (data_dir / "problems").resolve() else None


def _read_problems(p):
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "MorphNet/1"

    def log_message(self, format, *args):
        pass

    def _json(self, status, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _err(self, status, msg):
        self._json(status, {"error": msg})
    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        if n > _MAX_BODY:
            self.rfile.read(n)
            raise ValueError("body too large")
        return json.loads(self.rfile.read(n))

    def _host_ok(self):
        a = self.server.allowed_hosts
        return (not a) or self.headers.get("Host", "").split(":")[0].lower() in a
    def _token_ok(self):
        if not self.server.token or self.path == "/" or self.path.startswith("/static/"):
            return True
        h = self.headers.get("X-Token") or ""
        auth = self.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            h = auth[7:].strip()
        q = parse_qs(urlparse(self.path).query)
        return h == self.server.token or self.server.token in q.get("token", [])

    def _run_dir(self, rid):
        p = self.server.data_dir / "runs" / rid
        return p if p.is_dir() else None
    def _go(self):
        t = time.perf_counter()
        try:
            self._route()
        except (ValueError, json.JSONDecodeError) as e:
            self._err(400, str(e))
        except Exception:
            logger.exception("fail")
            try:
                self._err(500, "internal")
            except Exception:
                pass
        logger.info("%s %s %d %.1fms", self.command, self.path, getattr(self, "code", 0), (time.perf_counter() - t) * 1000)

    def _route(self):
        if not self._host_ok():
            return self._err(403, "host not allowed")
        if not self._token_ok():
            return self._err(401, "unauthorized")
        m = self.command
        p = urlparse(self.path).path
        q = urlparse(self.path).query
        if m == "GET" and p == "/":
            return self._file("index.html")
        if m == "GET" and p.startswith("/static/"):
            return self._file(p[8:])
        if m == "GET" and p == "/api/health":
            return self._health()
        if m == "GET" and p == "/api/runs":
            return self._runs()
        if m == "GET" and p.startswith("/api/runs/") and "/" not in p[10:]:
            return self._run_detail(p[10:])
        if m == "DELETE" and p.startswith("/api/runs/") and "/" not in p[10:]:
            return self._del_run(p[10:])
        if m == "GET" and p == "/api/problems":
            return self._problems()
        if m == "GET" and p.startswith("/api/problems/"):
            return self._problem_get(p[14:])
        if m == "POST" and p.startswith("/api/problems/"):
            return self._problem_post(p[14:])
        if m == "DELETE" and p.startswith("/api/problems/"):
            return self._problem_delete(p[14:])
        if m == "POST" and p == "/api/jobs":
            return self._mk_job()
        if m == "GET" and p == "/api/jobs":
            return self._jobs(q)
        if m == "POST" and p.startswith("/api/jobs/"):
            return self._job_post(p[10:])
        if m == "POST" and p.startswith("/api/runs/") and p.endswith("/files"):
            return self._files(p[10:-6])
        if m == "POST" and p == "/api/chat":
            return self._chat()
        return self._err(404, "not found")

    def _file(self, name):
        if ".." in name or "/" in name or "\\" in name:
            return self._err(403, "invalid path")
        f = self.server.web_dir / name
        if not f.is_file():
            return self._err(404, "not found")
        ext = f.suffix
        b = f.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", _CT.get(ext, "application/octet-stream"))
        self.send_header("Content-Length", str(len(b)))
        if ext in _CT:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)
    def _health(self):
        d = self.server.data_dir
        self._json(200, {"ok": True, "version": 1, "data_dir": str(d), "jobs": {
            "pending": len(list((d / "jobs" / "pending").glob("*.json"))),
            "claimed": len(list((d / "jobs" / "claimed").glob("*.json")))}})

    def _runs(self):
        out = []
        rd = self.server.data_dir / "runs"
        for d in sorted(rd.iterdir()) if rd.exists() else []:
            if not d.is_dir():
                continue
            meta = _load_json(d / "meta.json")
            if not isinstance(meta, dict):
                logger.warning("skipping corrupt run %s", d.name)
                continue
            probs = _load_json(d / "problems.json") or []
            cfg = _load_json(d / "config.json") or {}
            out.append({"id": d.name, "generation": meta.get("generation", 0),
                        "updated": meta.get("updated", ""), "total_elapsed": meta.get("total_elapsed", 0.0),
                        "problems": len(probs), "solved": sum(1 for x in probs if isinstance(x, dict) and x.get("best_acc", 0) >= 1.0),
                        "best_score": max((x.get("best_acc", 0.0) for x in probs if isinstance(x, dict)), default=0.0),
                        "generations_target": cfg.get("generations", 0), "done": meta.get("done", False),
                        "sync_ts": meta.get("sync_ts")})
        self._json(200, out)

    def _run_detail(self, rid):
        d = self._run_dir(rid)
        if not d:
            return self._err(404, "run not found")
        result = {n[:-5]: _load_json(d / n) for n in _RUN_FILES}
        try:
            from morphnet.bestmodel import best_overall
            bm = best_overall(d)
            result["best_model"] = {
                "name": bm.name,
                "mean_score": bm.mean_score,
                "mean_acc": bm.mean_acc,
                "elements": bm.elements,
                "per_problem": bm.per_problem,
            }
        except FileNotFoundError:
            result["best_model"] = None
        self._json(200, result)

    def _del_run(self, rid):
        d = self._run_dir(rid)
        if not d:
            return self._err(404, "run not found")
        shutil.rmtree(d)
        self._json(200, {"deleted": True})

    def _problems(self):
        pd = self.server.data_dir / "problems"
        out = []
        if pd.exists():
            for f in sorted(pd.glob("*.jsonl")):
                with f.open("r", encoding="utf-8") as fh:
                    out.append({"file": f.name, "count": sum(1 for _ in fh if _.strip())})
        self._json(200, out)
    def _problem_get(self, path):
        p = _problem_path(self.server.data_dir, path)
        if not p or not p.exists():
            return self._err(404, "not found")
        self._json(200, {"file": path, "problems": [
            {"id": o.get("id", ""), "input": o.get("input", ""), "output": o.get("output", ""), "kind": o.get("kind", "train")}
            for o in _read_problems(p)]})
    def _problem_post(self, path):
        b = self._body()
        inp, out = b.get("input"), b.get("output")
        if not isinstance(inp, str) or not isinstance(out, str) or not inp or not out:
            return self._err(400, "input and output must be non-empty strings")
        p = _problem_path(self.server.data_dir, path)
        if not p:
            return self._err(400, "invalid file")
        p.parent.mkdir(parents=True, exist_ok=True)
        obj = {"id": problem_id(inp, out), "input": inp, "output": out, "kind": "train"}
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        return self._json(200, obj)

    def _problem_delete(self, path):
        file, pid = path.split("/", 1)
        p = _problem_path(self.server.data_dir, file)
        if not p or not p.exists():
            return self._err(404, "not found")
        all_ = _read_problems(p)
        kept = [o for o in all_ if o.get("id") != pid]
        if len(kept) == len(all_):
            return self._err(404, "problem not found")
        tmp = p.with_suffix(p.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            for o in kept:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
        os.replace(tmp, p)
        self._json(200, {"deleted": True})
    def _mk_job(self):
        b = self._body()
        job = {"id": str(uuid.uuid4()), "run_id": b.get("run_id"), "params": {
            "problems_file": b.get("problems_file"), "generations": int(b.get("generations", 0)),
            "population": int(b.get("population", 0)), "speed": float(b.get("speed", 1.0)),
            "max_iters": int(b.get("max_iters", 0))}, "created": time.time(), "status": "pending"}
        (self.server.data_dir / "jobs" / "pending").mkdir(parents=True, exist_ok=True)
        save_json(self.server.data_dir / "jobs" / "pending" / (job["id"] + ".json"), job)
        self._json(200, job)

    def _jobs(self, query):
        st = parse_qs(query).get("status", [None])[0]
        sts = [st] if st in ("pending", "claimed", "done") else ("pending", "claimed", "done")
        out = []
        for s in sts:
            for f in sorted((self.server.data_dir / "jobs" / s).glob("*.json")):
                o = _load_json(f)
                if o is not None:
                    out.append(o)
        self._json(200, out)

    def _job_post(self, path):
        jid, _, action = path.partition("/")
        if action == "claim":
            return self._claim(jid)
        if action == "complete":
            return self._complete(jid)
        return self._err(404, "not found")

    def _claim(self, jid):
        with self.server.claim_lock:
            pd = self.server.data_dir / "jobs" / "pending" / f"{jid}.json"
            cd = self.server.data_dir / "jobs" / "claimed" / f"{jid}.json"
            if not pd.exists():
                return self._err(404, "job not found")
            b = self._body()
            job = _load_json(pd)
            if not isinstance(job, dict):
                return self._err(500, "internal")
            job.update({"status": "claimed", "worker": b.get("worker", "anonymous"), "claimed_at": time.time()})
            save_json(cd, job)
            os.remove(pd)
            run = {}
            if job.get("run_id"):
                d = self._run_dir(job["run_id"])
                if d:
                    run = {n[:-5]: _load_json(d / n) for n in _RUN_FILES}
            self._json(200, {"job": job, "run": run})

    def _complete(self, jid):
        cd = self.server.data_dir / "jobs" / "claimed" / f"{jid}.json"
        dd = self.server.data_dir / "jobs" / "done" / f"{jid}.json"
        if not cd.exists():
            return self._err(404, "job not found")
        b = self._body()
        job = _load_json(cd)
        if not isinstance(job, dict):
            return self._err(500, "internal")
        job.update({"status": "done", "ok": bool(b.get("ok", False)), "generation": b.get("generation"),
                    "error": b.get("error"), "finished_at": time.time()})
        dd.parent.mkdir(parents=True, exist_ok=True)
        save_json(dd, job)
        try:
            os.remove(cd)
        except FileNotFoundError:
            pass
        self._json(200, job)

    def _files(self, rid):
        d = self.server.data_dir / "runs" / rid
        d.mkdir(parents=True, exist_ok=True)
        b = self._body()
        files = b.get("files", {})
        if not isinstance(files, dict):
            return self._err(400, "files object expected")
        total = 0
        for name, payload in files.items():
            if name not in _RUN_FILES:
                return self._err(400, f"invalid file: {name}")
            total += len(json.dumps(payload).encode())
            if total > _MAX_BODY:
                return self._err(400, "payload too large")
        written = []
        for name, payload in files.items():
            tmp = (d / name).with_suffix(".tmp")
            save_json(tmp, payload)
            os.replace(tmp, d / name)
            written.append(name)
        self._json(200, {"written": written})

    def _chat(self):
        from dataclasses import asdict
        from morphnet.bestmodel import best_overall

        b = self._body()
        rid, inp = b.get("run_id"), b.get("input")
        if not isinstance(rid, str) or not isinstance(inp, str):
            return self._err(400, "run_id and input required")
        if len(inp) > 2000:
            return self._err(400, "input too long (max 2000 characters)")
        d = self._run_dir(rid)
        if not d:
            return self._err(404, "run not found")

        meta_path = d / "meta.json"
        mtime = meta_path.stat().st_mtime if meta_path.exists() else 0.0
        cached = self.server.chat_cache.get(rid)
        if cached and cached[0] == mtime:
            bm = cached[1]
        else:
            bm = best_overall(d)
            self.server.chat_cache[rid] = (mtime, bm)

        net = bm.network
        trace: list = []
        r = net.solve(inp, trace=trace)
        match = None
        probs = _load_json(d / "problems.json") or []
        for p in probs:
            if isinstance(p, dict) and similarity(p.get("input", ""), inp) >= 0.9999:
                match = {"target": p.get("output", ""), "accuracy": similarity(r.output, p.get("output", ""))}
                break
        self._json(200, {
            "output": r.output,
            "iterations": r.iterations,
            "cost": r.cost,
            "model": bm.name,
            "mean_score": bm.mean_score,
            "mean_acc": bm.mean_acc,
            "elements": bm.elements,
            "match": match,
            "trace": [asdict(step) for step in trace],
        })

    do_GET = do_POST = do_DELETE = _go
    def do_OPTIONS(self): self.send_response(204); self.end_headers()


class _Server(ThreadingHTTPServer):
    allow_reuse_address = True
    def __init__(self, server_address, handler, *, data_dir, web_dir, token=None, allowed_hosts=None):
        super().__init__(server_address, handler)
        self.data_dir, self.web_dir = Path(data_dir), Path(web_dir)
        self.token = token
        self.allowed_hosts = set(allowed_hosts) if allowed_hosts else None
        self.claim_lock = threading.Lock()
        self.chat_cache: dict[str, tuple[float, object]] = {}

def create_server(data_dir, host="127.0.0.1", port=47720, token=None, allowed_hosts=None):
    return _Server((host, port), Handler, data_dir=data_dir,
                   web_dir=Path(__file__).resolve().parent, token=token, allowed_hosts=allowed_hosts)


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=os.environ.get("MORPHNET_DATA", "./data"))
    p.add_argument("--host", default=os.environ.get("MORPHNET_BIND", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("MORPHNET_PORT", "47720")))
    p.add_argument("--token", default=os.environ.get("MORPHNET_TOKEN"))
    p.add_argument("--allowed-hosts", default=os.environ.get("MORPHNET_ALLOWED_HOSTS"))
    a = p.parse_args(argv)
    allowed = {h.strip().lower() for h in a.allowed_hosts.split(",") if h.strip()} if a.allowed_hosts else None
    s = create_server(Path(a.data), host=a.host, port=a.port, token=a.token, allowed_hosts=allowed)
    logger.info("listening on %s:%d", a.host, a.port)
    try: s.serve_forever()
    except KeyboardInterrupt: pass
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    raise SystemExit(main())
