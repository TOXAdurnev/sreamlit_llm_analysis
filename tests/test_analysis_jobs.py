from __future__ import annotations

import time
import unittest
import uuid

from analysis_jobs import (
    analysis_job_snapshot, forget_analysis_job, request_analysis_stop,
    start_analysis_job,
)


class AnalysisJobsTest(unittest.TestCase):
    def test_background_job_can_stop_after_checkpointed_progress(self):
        job_id = uuid.uuid4().hex

        def worker(progress, _cancelled):
            for index in range(1, 101):
                time.sleep(0.005)
                progress(index, 100)
            return "finished"

        start_analysis_job(job_id, worker, 100)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            snapshot = analysis_job_snapshot(job_id)
            if snapshot and snapshot["completed"] >= 3:
                break
            time.sleep(0.01)
        self.assertTrue(request_analysis_stop(job_id))

        while time.monotonic() < deadline:
            snapshot = analysis_job_snapshot(job_id)
            if snapshot and snapshot["status"] == "stopped":
                break
            time.sleep(0.01)
        self.assertEqual(snapshot["status"], "stopped")
        self.assertGreaterEqual(snapshot["completed"], 3)
        self.assertLess(snapshot["completed"], 100)
        forget_analysis_job(job_id)
        self.assertIsNone(analysis_job_snapshot(job_id))


if __name__ == "__main__":
    unittest.main()
