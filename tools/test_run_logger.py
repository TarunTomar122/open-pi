"""Run with python3 tools/test_run_logger.py. No publishing or external dependencies."""
import json
import tempfile
import unittest

from run_logger import RunLogger


class TestResume(unittest.TestCase):
    def test_append_metrics(self):
        for previous in ('{"step": 1}', '{"step": 1}\n', ''):
            with self.subTest(previous=previous), tempfile.TemporaryDirectory() as out:
                log = RunLogger(out, "test", 2, {}, publish=False)
                log.close()
                metrics = log.dir / "metrics.jsonl"
                metrics.write_text(previous)

                log = RunLogger(out, "test", 2, {}, publish=False)
                log.log(2)
                log.close()

                lines = metrics.read_text().splitlines()
                self.assertEqual([json.loads(line)["step"] for line in lines], [1, 2] if previous else [2])
                self.assertEqual(json.loads((log.dir / "status.json").read_text())["step"], 2)


if __name__ == "__main__":
    unittest.main()
