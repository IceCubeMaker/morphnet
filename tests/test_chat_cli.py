"""Tests for the terminal chat CLI."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from morphnet.cli import main
from morphnet.elements import IOConnector, Merger, Node, Splitter
from morphnet.model import Network
from morphnet.problems import Problem, ProblemSet
from morphnet.store import save_json


class TestChatCli(unittest.TestCase):
    def _make_run(self):
        d = Path(tempfile.mkdtemp())
        net = Network(
            name="echo",
            split_in=Splitter(frac=0.5),
            split_out=Splitter(frac=0.5),
            connectors=[IOConnector("il", "ol")],
            merger=Merger(mode="take_first", sep="", fallback_slot="il"),
            delegators=[],
            head=Node(a="", b="$0", c="$0"),
            max_iters=0,
        )
        ps = ProblemSet()
        ps.add(Problem(id="p1", input="abc", output="abc"))
        ps.save(d / "problems.json")
        save_json(d / "best.json", [net.to_dict()])
        save_json(d / "champions.json", {"version": 3, "champions": {}, "groups": {}, "group_defs": []})
        save_json(d / "config.json", {"speed_ref": 80.0, "size_ref": 60.0})
        save_json(d / "meta.json", {"generation": 1})
        return d

    def test_json_mode_outputs_trace(self):
        d = self._make_run()
        stdin = StringIO("abc\nhello\n")
        stdout = StringIO()
        with patch.object(sys, "stdin", stdin), patch.object(sys, "stdout", stdout):
            rc = main(["chat", "--run", str(d), "--json"])
        self.assertEqual(rc, 0)
        lines = [ln for ln in stdout.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 2)
        for ln in lines:
            obj = json.loads(ln)
            self.assertIn("trace", obj)
            self.assertIsInstance(obj["trace"], list)
            self.assertGreater(len(obj["trace"]), 0)

    def test_no_trace_flag(self):
        d = self._make_run()
        stdin = StringIO("abc\n")
        stdout = StringIO()
        with patch.object(sys, "stdin", stdin), patch.object(sys, "stdout", stdout):
            rc = main(["chat", "--run", str(d), "--no-trace"])
        self.assertEqual(rc, 0)
        out = stdout.getvalue()
        self.assertIn("answer:", out)
        self.assertNotIn("why", out)


if __name__ == "__main__":
    unittest.main()
