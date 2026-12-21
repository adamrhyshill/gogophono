"""The scheduler's job IDs: read from the submit reply, kept beside each job
script, and gathered for a batch (batch_job_ids.csv, the results summary)."""

import csv
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.io_menu import hpc_scripts as hpc
from gogophono.optimisation import opt_process
from gogophono.phonopy_calcs import phonopy_process as pp
from gogophono.tools import submission
from gogophono.workflow import status_report as sr


class ParseJobIdTests(unittest.TestCase):
    def test_slurm_and_sge_replies(self):
        self.assertEqual(hpc.parse_job_id("Submitted batch job 123456"), "123456")
        self.assertEqual(
            hpc.parse_job_id('Your job 98765 ("VASP_elastic") has been submitted'),
            "98765",
        )
        self.assertEqual(
            hpc.parse_job_id('Your job-array 4321.1-10:1 ("VASP_phon") has been submitted'),
            "4321",
        )
        self.assertIsNone(hpc.parse_job_id(""))
        self.assertIsNone(hpc.parse_job_id("something else"))

    def test_job_id_of_a_submit_result(self):
        self.assertEqual(hpc.job_id_of("555"), "555")
        self.assertIsNone(hpc.job_id_of(True))
        self.assertIsNone(hpc.job_id_of(False))

    def test_submit_job_returns_the_id(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        job = tmp / "job.sub"
        job.write_text("#!/bin/bash\n")
        reply = mock.Mock(stdout="Submitted batch job 777\n")
        with mock.patch.object(hpc.sp, "run", return_value=reply), \
                mock.patch.object(hpc, "get_config", return_value={"type": "SLURM"}), \
                mock.patch("sys.stdout", io.StringIO()):
            self.assertEqual(hpc.submit_job(job), "777")


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def record(self, script):
        return json.loads(Path(str(script) + submission.RECORD_SUFFIX).read_text())


class RecordTests(_Tmp):
    def test_the_id_is_kept_and_earlier_ones_remembered(self):
        script = self.tmp / "job.sub"
        submission.record_submission(script, True, job_id="100")
        self.assertEqual(self.record(script)["job_id"], "100")
        submission.record_submission(script, True, job_id="200")
        record = self.record(script)
        self.assertEqual((record["job_id"], record["earlier_job_ids"]), ("200", ["100"]))
        # a refused resubmission has no ID of its own, but keeps the history
        submission.record_submission(script, False)
        record = self.record(script)
        self.assertIsNone(record["job_id"])
        self.assertEqual(record["earlier_job_ids"], ["100", "200"])

    def test_a_dry_run_has_no_id(self):
        script = self.tmp / "job.sub"
        submission.record_submission(script, False, dry_run=True, job_id="1")
        self.assertIsNone(self.record(script)["job_id"])

    def test_every_stage_records_the_id(self):
        script = self.tmp / "job.sub"
        with mock.patch.object(pp.hpc, "submit_job", return_value="4242"):
            self.assertTrue(pp._submit_or_dry(script, dry_run=False))
        self.assertEqual(self.record(script)["job_id"], "4242")

    def test_an_optimisation_records_the_id(self):
        opt_process._record_opt_submission(self.tmp, "31337")
        data = json.loads((self.tmp / opt_process.OPT_SUBMIT_RECORD).read_text())
        self.assertEqual((data["submitted"], data["job_id"]), (True, "31337"))


class BatchTableTests(_Tmp):
    def setUp(self):
        super().setUp()
        self.struct = self.tmp / "STO"
        phon = self.struct / "2_phonopy_calcs"
        (phon / "disp-001").mkdir(parents=True)
        opt = self.struct / "1_structure_optimisation"
        opt.mkdir()
        opt_process._record_opt_submission(opt, "10")
        submission.record_submission(phon / "phonopy_VASP.sub", True, job_id="20")
        submission.record_submission(phon / "phonopy_VASP.sub", True, job_id="21")
        # inside a displacement folder: not searched
        submission.record_submission(phon / "disp-001" / "x.sub", True, job_id="99")
        elastic = self.struct / "3_electrical_calcs" / "elastic"
        elastic.mkdir(parents=True)
        submission.record_submission(elastic / "elastic.sub", False, dry_run=True)

    def test_records_and_latest_ids(self):
        records = submission.job_records(self.struct)
        self.assertEqual(
            [(r["folder"], r["job_id"], r["status"]) for r in records],
            [
                ("1_structure_optimisation", "10", "queued"),
                ("2_phonopy_calcs", "21", "queued"),
                ("3_electrical_calcs/elastic", None, "dry run"),
            ],
        )
        self.assertEqual(
            submission.latest_job_ids(self.struct),
            {"1_structure_optimisation": "10", "2_phonopy_calcs": "21"},
        )

    def test_the_batch_table(self):
        path = sr.write_job_table(self.tmp, [self.struct])
        self.assertEqual(path, self.tmp / sr.JOB_TABLE_NAME)
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        phonons = next(r for r in rows if r["folder"] == "2_phonopy_calcs")
        self.assertEqual(
            (phonons["structure"], phonons["job_id"], phonons["earlier_job_ids"]),
            ("STO", "21", "20"),
        )

    def test_nothing_recorded_writes_no_table(self):
        empty = self.tmp / "MgO"
        empty.mkdir()
        self.assertIsNone(sr.write_job_table(self.tmp, [empty]))


if __name__ == "__main__":
    unittest.main()
