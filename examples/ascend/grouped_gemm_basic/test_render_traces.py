"""CPU tests of capture discovery, event integrity and immutable history."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import render_traces as renderer


class TraceViews(unittest.TestCase):
    def fixture(self, root, case="F99", capture="OPPROF_one"):
        collection = root / "returned" / "collection.json"
        trace = collection.parent / "profiles/device" / case / "tool" / capture / "trace.json"
        trace.parent.mkdir(parents=True)
        trace.write_text(
            json.dumps(
                {
                    "displayTimeUnit": "ns",
                    "traceEvents": [
                        {"ph": "M", "pid": 3, "name": "process_name"},
                        {"ph": "X", "pid": 3, "tid": "CUSTOM", "name": "</script>", "ts": 10.5, "dur": 0.25, "args": {"PC": "0x1"}},
                    ],
                }
            )
        )
        metadata = {"case": case, "candidate": "group3-v123", "collection": str(collection), "instruction_loss": []}
        return collection, trace, metadata

    def test_events_preserve_source_index_args_and_declared_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, trace, _ = self.fixture(Path(tmp))
            events, lanes, phases = renderer.load_trace(trace)
            self.assertEqual(events[0]["source_index"], 1)
            self.assertEqual(events[0]["raw"]["args"], {"PC": "0x1"})
            self.assertEqual((events[0]["start"], events[0]["duration"]), (10.5, 0.25))
            self.assertEqual((lanes, phases), ([("3", "CUSTOM")], {"M": 1, "X": 1}))

    def test_all_cases_and_captures_discovered_with_hash_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collection, trace, _ = self.fixture(root)
            _, trace2, _ = self.fixture(root, capture="OPPROF_two")
            collection.write_text(
                json.dumps(
                    {
                        "candidate_id": "group3-v123",
                        "mode": "device",
                        "cases": [
                            {
                                "case": "F99",
                                "raw_files": [
                                    {
                                        "path": p.relative_to(collection.parent / "profiles/device/F99/tool").as_posix(),
                                        "sha256": renderer.digest(p),
                                        "bytes": p.stat().st_size,
                                    }
                                    for p in (trace, trace2)
                                ],
                            }
                        ],
                    }
                )
            )
            captures = list(renderer.discover(root, "v123"))
            self.assertEqual(len(captures), 2)
            self.assertTrue(all(m["trace_manifest_verified"] for p, m in captures))
            trace.write_text("{}")
            with self.assertRaisesRegex(ValueError, "hash/size"):
                list(renderer.discover(root, "v123"))

    def test_capture_is_immutable_and_raw_source_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, trace, meta = self.fixture(root)
            before = renderer.digest(trace)

            def png(*args):
                args[-1].write_bytes(b"PNG test stub; actual matplotlib smoke checked separately")

            with mock.patch.object(renderer, "overview", side_effect=png) as plot:
                output, status = renderer.render_capture(trace, meta, root / "views", "v123", "us", "explicit test evidence")
                self.assertEqual(status, "created")
                again, status = renderer.render_capture(trace, meta, root / "views", "v123", "us", "explicit test evidence")
                self.assertEqual((again, status), (output, "existing"))
                self.assertEqual(plot.call_count, 1)
            self.assertEqual(renderer.digest(trace), before)
            self.assertEqual(output.parents[1].name, "v123")
            self.assertEqual(output.parent.name, "F99")
            html = (output / "pipeline.html").read_text()
            self.assertIn("\\u003c/script>", html)
            self.assertIn('"PC":"0x1"', html)
            for feature in ("onwheel", "onpointerdown", "ev.shiftKey", "source_event_index", "zoomIn"):
                self.assertIn(feature, html)
            (output / "overview.png").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "existing capture differs"):
                renderer.render_capture(trace, meta, root / "views", "v123", "us", "explicit test evidence")

    def test_invalid_intervals_and_path_labels_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            path.write_text(json.dumps([{"ph": "X", "ts": 1, "dur": -1}]))
            with self.assertRaisesRegex(ValueError, "invalid interval"):
                renderer.load_trace(path)
            for value in ("../v1", "a/b", "", ".."):
                with self.assertRaises(ValueError):
                    renderer.slug(value)


if __name__ == "__main__":
    unittest.main()
