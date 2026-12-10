"""Tests for morphnet.sync.GitSync."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from morphnet.sync import GitSync, _default_workdir


@unittest.skipUnless(shutil.which("git"), "Git is not installed")
class TestGitSync(unittest.TestCase):
    def _run_git(self, *args, cwd=None):
        env = {
            **dict(subprocess.os.environ),
            "GIT_TERMINAL_PROMPT": "0",
        }
        return subprocess.run(
            ["git", "-c", "init.defaultBranch=main", "-c", "user.email=morphnet@test", "-c", "user.name=Test", *args],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )

    def _make_run_dir(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        for fname in ("meta.json", "problems.json", "champions.json", "emergent.json", "best.json", "config.json"):
            (path / fname).write_text(f'{{"file": "{fname}"}}\n', encoding="utf-8")

    def _seed_bare(self, bare: Path, tmp: Path) -> None:
        seed = Path(tmp) / "seed"
        seed.mkdir()
        self._run_git("init", cwd=seed)
        (seed / "README.md").write_text("# repo\n", encoding="utf-8")
        self._run_git("add", "README.md", cwd=seed)
        self._run_git("commit", "-m", "init", cwd=seed)
        self._run_git("push", str(bare), "main", cwd=seed)

    def test_push_run_to_bare_repo_preserves_existing_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            bare = Path(tmp) / "repo.git"
            run_dir = Path(tmp) / "myrun"
            self._run_git("init", "--bare", str(bare))
            self._seed_bare(bare, Path(tmp))
            self._make_run_dir(run_dir)

            sync = GitSync(str(bare), branch="main", workdir=Path(tmp) / "sync", log=lambda _: None)
            ok = sync.push_run(run_dir, "myrun", "test commit")
            self.assertTrue(ok)

            log = self._run_git("--git-dir", str(bare), "log", "--oneline")
            self.assertEqual(len(log.stdout.strip().splitlines()), 2)

            show = self._run_git("--git-dir", str(bare), "show", "--name-only")
            self.assertIn("runs/myrun/champions.json", show.stdout)

    def test_push_run_to_empty_bare_repo_makes_exactly_one_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            bare = Path(tmp) / "repo.git"
            run_dir = Path(tmp) / "myrun"
            self._run_git("init", "--bare", str(bare))
            self._make_run_dir(run_dir)

            sync = GitSync(str(bare), branch="main", workdir=Path(tmp) / "sync", log=lambda _: None)
            ok = sync.push_run(run_dir, "myrun", "test commit")
            self.assertTrue(ok)

            log = self._run_git("--git-dir", str(bare), "log", "--oneline")
            self.assertEqual(len(log.stdout.strip().splitlines()), 1)

            ls = self._run_git("--git-dir", str(bare), "ls-tree", "-r", "HEAD")
            self.assertNotIn("README.md", ls.stdout)
            self.assertIn("runs/myrun/champions.json", ls.stdout)

    def test_pull_run_round_trips_champions(self):
        with tempfile.TemporaryDirectory() as tmp:
            bare = Path(tmp) / "repo.git"
            run_dir = Path(tmp) / "myrun"
            pull_dir = Path(tmp) / "pulled"
            self._run_git("init", "--bare", str(bare))
            self._seed_bare(bare, Path(tmp))
            self._make_run_dir(run_dir)
            (run_dir / "champions.json").write_text('{"roundtrip": true}\n', encoding="utf-8")

            sync = GitSync(str(bare), branch="main", workdir=Path(tmp) / "sync", log=lambda _: None)
            self.assertTrue(sync.push_run(run_dir, "myrun", "test commit"))
            self.assertTrue(sync.pull_run(pull_dir, "myrun"))

            original = (run_dir / "champions.json").read_bytes()
            pulled = (pull_dir / "champions.json").read_bytes()
            self.assertEqual(original, pulled)

    def test_disabled_empty_repo(self):
        sync = GitSync("", log=lambda _: None)
        self.assertFalse(sync.enabled)
        self.assertFalse(sync.ensure())
        self.assertFalse(sync.push_run(Path("/tmp"), "x", "m"))
        self.assertFalse(sync.pull_run(Path("/tmp"), "x"))

    def test_nonexistent_repo_path_returns_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            sync = GitSync(str(Path(tmp) / "does" / "not" / "exist"), log=lambda _: None)
            self.assertFalse(sync.ensure())
            self.assertFalse(sync.push_run(Path(tmp) / "run", "x", "m"))
            self.assertFalse(sync.pull_run(Path(tmp) / "run", "x"))

    def test_default_workdir_uses_cache_and_is_unique(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp) / "cwd"
            cwd.mkdir()
            import os

            old_cwd = os.getcwd()
            try:
                os.chdir(cwd)
                a = _default_workdir("repo-a")
                b = _default_workdir("repo-b")
                self.assertNotEqual(a, b)
                self.assertIn(".cache", str(a))
                self.assertNotIn(str(cwd), str(a))
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
