import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

import fpv_beatmatch as bm
import resolve_project


class MontageTests(unittest.TestCase):
    def setUp(self):
        self.flights = []
        for name, n in [("a", 153), ("b", 620)]:
            fl = bm.Flight(name, [(Path(name), 0, n/50)], None, None, np.ones(n, bool),
                           np.arange(3, n, 25))
            self.flights.append((fl, 0, n))
        self.song = bm.Song(Path("test.wav"), 501, np.arange(0, 501, 25), np.array([], int), 120)

    def test_continuous(self):
        item = bm.plan(self.flights, self.song, 2, "beat", 1)
        pos = 0
        last = {}
        for cut in item["cuts"]:
            self.assertEqual(round(cut["song_start"]*50), pos)
            pos += round(cut["dur"]*50)
            path = cut["video"]
            self.assertGreaterEqual(round(cut["video_start"]*50), last.get(path, 0))
            last[path] = round((cut["video_start"] + cut["dur"])*50)
        self.assertEqual(pos, 501)
        self.assertEqual(set(last), {"a", "b"})
        self.assertLessEqual(last["a"], 153)
        self.assertLessEqual(last["b"], 620)

    def test_too_long(self):
        self.song.n_frames = 800
        self.assertIsNone(bm.plan(self.flights, self.song, 2, "beat", 1))

    @patch("subprocess.run")
    def test_playlist(self, run):
        with tempfile.TemporaryDirectory() as tmp:
            track = Path(tmp) / "track.m4a"
            track.touch()
            run.return_value.stdout = f"{track}\n{track}\n"
            self.assertEqual(bm.playlist("https://youtube.com/playlist?list=test",
                                         Path(tmp), 3), [track])
            self.assertIn("--yes-playlist", run.call_args.args[0])
            self.assertIn("3", run.call_args.args[0])

    @patch("subprocess.check_output", return_value="30000/1001")
    @patch("subprocess.run")
    def test_console(self, *_):
        with tempfile.TemporaryDirectory() as tmp:
            item = bm.plan(self.flights, self.song, 2, "beat", 1)
            folder = resolve_project.prepare(item, Path(tmp))
            app = MagicMock()
            exec((folder/"build.py").read_text(encoding="utf8"), {"resolve": app, "__name__": "test"})
            manager = app.GetProjectManager.return_value
            pool = manager.CreateProject.return_value.GetMediaPool.return_value
            calls = pool.AppendToTimeline.call_args_list
            self.assertEqual(len(calls), len(item["cuts"])+1)
            self.assertEqual(calls[-1].args[0][0]["mediaType"], 2)
            manager.ExportProject.assert_called_once()
