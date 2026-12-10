"""Optional git/GitHub persistence for MorphNet run directories."""
from __future__ import annotations

import hashlib
import os
import shutil
import signal
import subprocess
from pathlib import Path
from typing import Any, Callable

from morphnet.store import load_json, save_json

__all__ = ["GitSync"]

_RUN_FILES = (
    "meta.json",
    "problems.json",
    "champions.json",
    "emergent.json",
    "best.json",
    "config.json",
)


_GIT_CONFIG_ARGS = [
    "-c",
    "init.defaultBranch=main",
    "-c",
    "user.email=morphnet@local",
    "-c",
    "user.name=MorphNet",
]


def _last_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[-1] if lines else ""


def _default_workdir(repo: str) -> Path:
    digest = hashlib.sha1(repo.encode()).hexdigest()[:16]
    return Path.home() / ".cache" / "morphnet" / "sync" / digest


class GitSync:
    """Mirror a run directory to/from a git repository."""

    def __init__(
        self,
        repo: str,
        branch: str = "main",
        workdir: Path | None = None,
        timeout: float = 120.0,
        log: Callable[[str], Any] = print,
    ) -> None:
        self.repo = repo
        self.branch = branch
        self.timeout = timeout
        self.log = log
        self.workdir = Path(workdir) if workdir is not None else _default_workdir(repo)

    @property
    def enabled(self) -> bool:
        return bool(self.repo) and bool(shutil.which("git"))

    def _run_git(self, args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
        env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_SSH_COMMAND": "ssh -o BatchMode=yes",
        }
        proc = subprocess.Popen(
            ["git", *_GIT_CONFIG_ARGS, *args],
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)

    def ensure(self) -> bool:
        """Clone the repo if missing, otherwise fetch+reset to the branch."""
        if not self.enabled:
            return False
        try:
            ls = self._run_git(["ls-remote", "--heads", self.repo, self.branch])
            if ls.returncode != 0:
                self.log(f"GitSync remote warning: {_last_line(ls.stderr)}")
                return False

            refs = [line.split()[0] for line in ls.stdout.strip().splitlines() if line.strip()]
            self.workdir.mkdir(parents=True, exist_ok=True)
            git_dir = self.workdir / ".git"

            if refs:
                if git_dir.exists():
                    fetch = self._run_git(["fetch", "origin", self.branch], cwd=self.workdir)
                    if fetch.returncode != 0:
                        self.log(f"GitSync fetch warning: {_last_line(fetch.stderr)}")
                        return False
                    ahead_proc = self._run_git(["rev-list", "--count", "@{u}..HEAD"], cwd=self.workdir)
                    try:
                        ahead = int(ahead_proc.stdout.strip()) if ahead_proc.returncode == 0 else 0
                    except ValueError:
                        ahead = 0
                    if ahead == 0:
                        reset = self._run_git(
                            ["reset", "--hard", f"origin/{self.branch}"],
                            cwd=self.workdir,
                        )
                        if reset.returncode != 0:
                            self.log(f"GitSync reset warning: {_last_line(reset.stderr)}")
                            return False
                    else:
                        pull = self._run_git(
                            ["pull", "--rebase", "--autostash", "origin", self.branch],
                            cwd=self.workdir,
                        )
                        if pull.returncode != 0:
                            self._run_git(["rebase", "--abort"], cwd=self.workdir)
                            self.log(f"GitSync pull warning: {_last_line(pull.stderr)}")
                            return False
                else:
                    clone = self._run_git(
                        ["clone", "--depth", "1", "--branch", self.branch, self.repo, str(self.workdir)],
                    )
                    if clone.returncode != 0:
                        self.log(f"GitSync clone warning: {_last_line(clone.stderr)}")
                        return False
                return True

            # Remote exists but has no refs for this branch: init a fresh repo.
            if not git_dir.exists():
                init = self._run_git(["init"], cwd=self.workdir)
                if init.returncode != 0:
                    self.log(f"GitSync init warning: {_last_line(init.stderr)}")
                    return False
                remote = self._run_git(["remote", "add", "origin", self.repo], cwd=self.workdir)
                if remote.returncode != 0:
                    self.log(f"GitSync remote warning: {_last_line(remote.stderr)}")
                    return False
                checkout = self._run_git(["checkout", "-b", self.branch], cwd=self.workdir)
                if checkout.returncode != 0:
                    self.log(f"GitSync checkout warning: {_last_line(checkout.stderr)}")
                    return False
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"GitSync ensure warning: {exc}")
            return False

    def push_run(self, run_dir: Path | str, run_name: str, message: str) -> bool:
        """Copy run files into the mirror, commit, and push."""
        if not self.ensure():
            return False
        try:
            dest = self.workdir / "runs" / run_name
            dest.mkdir(parents=True, exist_ok=True)
            run_dir = Path(run_dir)
            for fname in _RUN_FILES:
                src = run_dir / fname
                if src.exists():
                    shutil.copy2(src, dest / fname)

            add_res = self._run_git(["add", "-A"], cwd=self.workdir)
            if add_res.returncode != 0:
                self.log(f"GitSync add warning: {_last_line(add_res.stderr)}")
                return False

            diff_res = self._run_git(["diff", "--cached", "--quiet"], cwd=self.workdir)
            if diff_res.returncode == 0:
                return True

            commit_res = self._run_git(["commit", "-m", message], cwd=self.workdir)
            if commit_res.returncode != 0:
                self.log(f"GitSync commit warning: {_last_line(commit_res.stderr)}")
                return False

            push_res = self._run_git(["push", "origin", self.branch], cwd=self.workdir)
            if push_res.returncode != 0:
                self._run_git(
                    ["pull", "--rebase", "--autostash", "origin", self.branch],
                    cwd=self.workdir,
                )
                push_res = self._run_git(["push", "origin", self.branch], cwd=self.workdir)
                if push_res.returncode != 0:
                    self.log(f"GitSync push warning: {_last_line(push_res.stderr)}")
                    return False
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"GitSync push warning: {exc}")
            return False

    def pull_run(self, run_dir: Path | str, run_name: str) -> bool:
        """Copy run files from the mirror into ``run_dir``."""
        if not self.ensure():
            return False
        try:
            src = self.workdir / "runs" / run_name
            if not src.exists():
                self.log(f"GitSync pull warning: run {run_name} not found")
                return False
            run_dir = Path(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)
            for fpath in src.iterdir():
                if fpath.is_file():
                    shutil.copy2(fpath, run_dir / fpath.name)
            meta_path = run_dir / "meta.json"
            if meta_path.exists():
                meta = load_json(meta_path)
                if isinstance(meta, dict):
                    meta["done"] = False
                    meta["interrupted"] = False
                    save_json(meta_path, meta)
            return True
        except Exception as exc:  # noqa: BLE001
            self.log(f"GitSync pull warning: {exc}")
            return False
