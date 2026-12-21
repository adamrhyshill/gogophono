"""Guidance through the workflow for a new user: what the progress checklist
asks for and when, and the menu defaults that keep a batch on track.

- unstable structures wait at the phonons instead of being offered phono3py
  and Branch B;
- Branch B waits for the BORN run (its dielectric check starts from it), and
  the HSE06 gap is only run on request;
- a BORN file built on an unconverged dielectric mesh is rebuilt from the
  converged one, and the kappa results made with it are set aside;
- a structure whose semi-local bands have no gap is a metal unless an HSE06
  gap or the treat_as_semiconductor file says otherwise;
- the cluster settings are checked before the convergence setup starts, and
  the kappa mesh is checked at the ends of the AMSET temperature grid.
"""

import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.io_menu import prompts
from gogophono.phono3py_calcs import phono3py_process as p3
from gogophono.phonopy_calcs import phonopy_process as pp
from gogophono.tensors import electrical
from gogophono.transport import amset_runs
from gogophono.workflow import status_report as sr
from gogophono.workflow import workflow as wf


# a BORN file phonopy can read (as phonopy-vasp-born writes it, for MgO)
BORN_TEXT = (
    "# epsilon and Z* of atoms 1 2\n"
    "   3.10000000    0.00000000    0.00000000    0.00000000    3.10000000    0.00000000    0.00000000    0.00000000    3.10000000\n"
    "   1.96000000    0.00000000    0.00000000    0.00000000    1.96000000    0.00000000    0.00000000    0.00000000    1.96000000\n"
    "  -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000    0.00000000    0.00000000    0.00000000   -1.96000000\n"
)
NEW_BORN = BORN_TEXT.replace("3.10000000", "3.20000000")

with mock.patch("gogophono.io_menu.config.load_workflow_config"), \
        mock.patch("gogophono.io_menu.config.ensure_user_templates"):
    from gogophono import main


class _Tmp(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.struct = self.tmp / "STO"
        self.opt = self.struct / "1_structure_optimisation"
        self.opt.mkdir(parents=True)
        self.phon = self.struct / pp.PHON_DIR_NAME
        self.phon.mkdir()


def _quiet():
    return mock.patch("sys.stdout", io.StringIO())


# ---------------------------------------------------------------------------
# metal or semiconductor


class BornStatusTests(_Tmp):
    def status(self, gap):
        with mock.patch.object(pp.vp, "get_band_gap_from_dir",
                               return_value=(gap, 0.0, gap)):
            return pp.born_status(self.opt)

    def write_hybrid_gap(self, gap):
        folder = pp._analysis_folder(self.opt, "electrical")
        folder.mkdir(parents=True)
        (folder / "band_gap.yaml").write_text(
            f"hybrid_gap:\n  gap: {gap}\n  metal: false\n"
        )

    def test_no_semi_local_gap_is_a_metal(self):
        self.assertEqual(self.status(0.0), ("metal", 0.0))

    def test_a_gapped_material_needs_born(self):
        self.assertEqual(self.status(1.2), ("missing", 1.2))

    def test_the_marker_file_makes_it_a_semiconductor(self):
        (self.struct / pp.SEMICONDUCTOR_MARKER).write_text("")
        self.assertEqual(self.status(0.0)[0], "missing")
        self.assertIn("marked as a semiconductor", pp.semiconductor_reason(self.opt))

    def test_an_hse06_gap_makes_it_a_semiconductor(self):
        self.write_hybrid_gap(0.31)
        self.assertEqual(self.status(0.0)[0], "missing")
        self.assertEqual(pp.semiconductor_reason(self.opt), "HSE06 gap 0.310 eV")

    def test_a_metallic_hse06_run_leaves_it_a_metal(self):
        self.write_hybrid_gap(0.0)
        self.assertEqual(self.status(0.0)[0], "metal")


# ---------------------------------------------------------------------------
# the checklist


def _status(**overrides):
    """An optimised structure with FORCE_SETS, nothing after it started."""
    status = {
        "optimised": True,
        "phonopy": {
            "started": True, "force_sets": True, "unstable": False,
            "born_file": False, "born_calc_set_up": False, "born_calc_done": False,
            "born_calc_failed": False, "born_calc_text": "not started (optional)",
        },
        "born": {"kind": "missing", "gap": 1.5, "semiconductor": None, "rebuild": None},
        "phono3py": {"started": False},
        "electrical": {"started": False},
        "amset": {"started": False, "ready": False, "results": False},
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(status.get(key), dict):
            status[key] = {**status[key], **value}
        else:
            status[key] = value
    return status


class UnstableStageTests(unittest.TestCase):
    def test_phono3py_waits_for_the_soft_modes(self):
        stage = sr._stage_phono3py(_status(phonopy={"unstable": True}))
        self.assertEqual((stage.tag, stage.action), ("wait", None))
        self.assertIn("unstable", stage.text)

    def test_branch_b_waits_for_the_soft_modes(self):
        stage = sr._stage_electrical(
            _status(phonopy={"unstable": True, "born_calc_set_up": True})
        )
        self.assertEqual(stage.tag, "wait")
        self.assertIn("unstable", stage.text)

    def test_a_stable_structure_is_offered_phono3py(self):
        stage = sr._stage_phono3py(_status())
        self.assertEqual((stage.tag, stage.action), ("next", "p3_submit"))


class BranchBStageTests(unittest.TestCase):
    def test_waits_for_the_phonons(self):
        stage = sr._stage_electrical(_status(
            phonopy={"force_sets": False, "born_calc_set_up": True},
        ))
        self.assertEqual((stage.tag, stage.action), ("wait", None))
        self.assertIn("after the phonons", stage.text)

    def test_an_unchecked_structure_is_checked_on_submission(self):
        stage = sr._stage_electrical(_status(phonopy={
            "born_calc_set_up": True, "stability_text": "not checked (Workflow 3 > 3)",
        }))
        self.assertEqual((stage.tag, stage.action), ("next", "elec_submit"))
        self.assertIn("stability check first", stage.text)

    def test_waits_for_the_born_run(self):
        stage = sr._stage_electrical(_status())
        self.assertEqual(stage.tag, "wait")
        self.assertIn("Workflow 4 > 1", stage.text)

    def test_starts_once_the_born_run_is_set_up(self):
        stage = sr._stage_electrical(_status(phonopy={"born_calc_set_up": True}))
        self.assertEqual((stage.tag, stage.action), ("next", "elec_submit"))

    def test_a_metal_needs_no_born_run(self):
        stage = sr._stage_electrical(_status(born={"kind": "metal", "gap": 0.0}))
        self.assertEqual(stage.action, "elec_submit")

    def elec(self, hybrid_state):
        states = {p: "complete" for p in electrical.PROPERTIES}
        states["hybrid_gap"] = hybrid_state
        return {"started": True, "states": states, "rows": [], "gaps_text": "",
                "n_done": 4, "n_total": 5, "collected": True}

    def test_an_hse06_gap_never_asked_for_is_not_counted(self):
        stage = sr._stage_electrical(_status(
            phonopy={"born_calc_set_up": True}, electrical=self.elec("none"),
        ))
        self.assertEqual(stage.tag, "done")
        self.assertIn("4/4 calculations finished", stage.text)

    def test_an_hse06_gap_set_up_but_not_sent_is_to_do(self):
        stage = sr._stage_electrical(_status(
            phonopy={"born_calc_set_up": True}, electrical=self.elec("prepared"),
        ))
        self.assertEqual((stage.tag, stage.action), ("next", "elec_submit"))


class BornStageTests(unittest.TestCase):
    def test_a_metal_needs_no_born(self):
        stage = sr._stage_born(_status(born={"kind": "metal", "gap": 0.0}))
        self.assertEqual(stage.tag, "done")
        self.assertIn("a metal", stage.text)

    def test_a_gapless_semiconductor_is_asked_for_its_born_run(self):
        stage = sr._stage_born(_status(born={
            "kind": "missing", "gap": 0.0, "semiconductor": "HSE06 gap 0.310 eV",
        }))
        self.assertEqual((stage.tag, stage.action), ("next", "born_submit"))
        self.assertIn("HSE06 gap 0.310 eV", stage.text)

    def test_a_born_file_on_a_coarse_mesh_is_rebuilt(self):
        stage = sr._stage_born(_status(
            phonopy={"born_file": True},
            born={"kind": "present", "rebuild": {"change": 0.08, "label": "k_12x12x12"}},
        ))
        self.assertEqual((stage.tag, stage.action), ("next", "born_rebuild"))
        self.assertIn("8.0%", stage.text)

    def test_an_unreadable_born_file_is_a_failure_not_done(self):
        stage = sr._stage_born(_status(phonopy={
            "born_file": False, "born_file_bad": True, "born_calc_done": True,
            "born_calc_text": "COMPLETE",
        }))
        self.assertEqual((stage.tag, stage.action), ("fail", "born_generate"))
        self.assertIn("unreadable", stage.text)

    def test_amset_for_a_metal_says_why_it_cannot_run(self):
        missing = [amset_runs.Missing("POP frequency", "Workflow 7 > 6", "")]
        stage = sr._stage_amset(_status(
            born={"kind": "metal", "gap": 0.0},
            amset={"started": True, "ready": False, "missing": missing,
                   "optional": []},
        ))
        self.assertEqual(stage.tag, "wait")
        self.assertIn("treated as a metal", stage.text)
        self.assertTrue(any(pp.SEMICONDUCTOR_MARKER in d for d in stage.details))


# ---------------------------------------------------------------------------
# rebuilding BORN from the converged dielectric mesh


def _complete_outcar(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "OUTCAR").write_text(
        " General timing and accounting informations for this job:\n"
    )


class BornRebuildTests(_Tmp):
    def setUp(self):
        super().setUp()
        (self.phon / "BORN").write_text(BORN_TEXT)
        self.dense = self.struct / electrical.ELEC_DIR_NAME / "dielectric" / "k_12x12x12"
        _complete_outcar(self.dense)
        patch = mock.patch.object(electrical, "_complete", return_value=True)
        patch.start()
        self.addCleanup(patch.stop)
        electrical.analysis_folder(self.opt).mkdir(parents=True)

    def record(self, change):
        electrical._write_born_check(
            self.opt, {"label": "k_12x12x12", "folder": self.dense}, change, 0.02
        )

    def test_due_when_the_born_mesh_is_off_the_converged_one(self):
        self.record(0.08)
        state = electrical.born_rebuild_state(self.opt)
        self.assertEqual(state["label"], "k_12x12x12")
        self.assertEqual(state["folder"], self.dense.resolve())

    def test_not_due_within_the_tolerance(self):
        self.record(0.01)
        self.assertIsNone(electrical.born_rebuild_state(self.opt))

    def test_not_due_once_built_from_the_converged_run(self):
        self.record(0.08)
        (self.phon / pp.BORN_SOURCE_RECORD).write_text(json.dumps(
            {"folder": "3_electrical_calcs/dielectric/k_12x12x12"}
        ))
        self.assertIsNone(electrical.born_rebuild_state(self.opt))

    def test_generate_reads_the_converged_run_and_records_it(self):
        self.record(0.08)
        (self.dense / "vasprun.xml").write_text("<x/>")
        ran = mock.Mock(return_value=mock.Mock(stdout=NEW_BORN))
        with mock.patch.object(pp.sp, "run", ran), \
                mock.patch.object(pp.vp, "check_complete", return_value=1), \
                mock.patch.object(pp.tensor_frames, "write_born_frames", return_value=None), \
                _quiet():
            self.assertEqual(electrical.rebuild_born(self.opt), "k_12x12x12")
        self.assertEqual(ran.call_args.kwargs["cwd"], self.dense)
        self.assertEqual((self.phon / "BORN").read_text(), NEW_BORN)
        self.assertEqual(pp.read_born_source(self.opt), self.dense.resolve())
        self.assertIsNone(electrical.born_rebuild_state(self.opt))


class RetireKappaTests(_Tmp):
    def setUp(self):
        super().setUp()
        self.phon3 = self.struct / pp.PHON3PY_DIR_NAME
        self.phon3.mkdir()
        self.analysis = pp._analysis_folder(self.opt, "lattice_thermal")
        self.analysis.mkdir(parents=True)

    def test_moves_every_kappa_result_and_nothing_else(self):
        (self.phon3 / "kappa-m121212.hdf5").write_text("k")
        (self.phon3 / "kappa-m121212.lbte.hdf5").write_text("k")
        (self.phon3 / "kappa_submitted_rta.json").write_text('{"meshes": []}')
        (self.phon3 / "fc3.hdf5").write_text("fc3")
        (self.analysis / "kappa_selection.json").write_text("{}")
        (self.analysis / "kappa_lattice_vs_T.csv").write_text("T")
        self.assertTrue(p3.kappa_results_exist(self.opt))
        self.assertEqual(p3.retire_kappa_results(self.opt, "old_BORN_x"), 5)
        self.assertFalse(p3.kappa_results_exist(self.opt))
        self.assertTrue((self.phon3 / "fc3.hdf5").exists())
        self.assertTrue((self.phon3 / "old_BORN_x" / "kappa-m121212.hdf5").exists())
        self.assertTrue((self.analysis / "old_BORN_x" / "kappa_selection.json").exists())

    def test_nothing_to_move(self):
        self.assertFalse(p3.kappa_results_exist(self.opt))
        self.assertEqual(p3.retire_kappa_results(self.opt, "old_BORN_x"), 0)


class BatchBornRebuildTests(_Tmp):
    def run_batch(self, retire, has_kappa=True):
        state = {"change": 0.08, "label": "k_12x12x12", "folder": self.tmp}
        retired = mock.Mock(return_value=3)
        pop = mock.Mock()
        with mock.patch.object(wf, "born_rebuilds_due", return_value=[(self.struct, state)]), \
                mock.patch.object(wf, "find_opt_final", return_value=self.opt), \
                mock.patch.object(wf.electrical, "rebuild_born", return_value="k_12x12x12"), \
                mock.patch.object(wf.phono3py_process, "kappa_results_exist",
                                  return_value=has_kappa), \
                mock.patch.object(wf.phono3py_process, "retire_kappa_results", retired), \
                mock.patch.object(wf, "batch_pop_frequencies", pop), \
                mock.patch("sys.stdout", io.StringIO()) as out:
            rebuilt = wf.batch_born_rebuild(self.tmp, retire_kappa=retire)
        return rebuilt, retired, pop, out.getvalue()

    def test_rebuilds_moves_kappa_aside_and_redoes_the_pop_frequency(self):
        rebuilt, retired, pop, out = self.run_batch(True)
        self.assertEqual(rebuilt, ["STO"])
        retired.assert_called_once()
        pop.assert_called_once_with(self.tmp, auto=True)
        self.assertIn("run the RTA sweep again (Workflow 5 > 3)", out)

    def test_keeps_kappa_when_asked(self):
        _, retired, _, out = self.run_batch(False)
        retired.assert_not_called()
        self.assertIn("were kept (STO)", out)

    def test_nothing_due(self):
        with mock.patch.object(wf, "born_rebuilds_due", return_value=[]), \
                mock.patch("sys.stdout", io.StringIO()) as out:
            self.assertEqual(wf.batch_born_rebuild(self.tmp), [])
        self.assertIn("No BORN file needs rebuilding", out.getvalue())


# ---------------------------------------------------------------------------
# Branch B submission


class BranchBSubmitTests(_Tmp):
    def _submit(self, verdict, checked=(), **kwargs):
        submit = mock.Mock(return_value=True)
        with mock.patch.object(wf, "_optimised_structure_dirs", return_value=[self.struct]), \
                mock.patch.object(wf, "find_opt_final", return_value=self.opt), \
                mock.patch.object(wf, "validate_opt_dir", return_value=True), \
                mock.patch.object(wf, "refresh_stability", return_value=(list(checked), [])), \
                mock.patch.object(sr, "phonon_verdict", return_value=verdict), \
                mock.patch.object(electrical, "property_states",
                                  return_value={"elastic": "none"}), \
                mock.patch.dict(wf.ELECTRICAL_SUBMIT, {"elastic": submit}), \
                mock.patch("sys.stdout", io.StringIO()) as out:
            wf.batch_electrical_submit(self.tmp, None, properties=("elastic",), **kwargs)
        return submit, out.getvalue()

    def test_unstable_structures_are_held_back(self):
        submit, out = self._submit("unstable")
        submit.assert_not_called()
        self.assertIn("Skipped as dynamically unstable", out)
        self.assertIn("STO", out)

    def test_structures_without_finished_phonons_wait(self):
        submit, out = self._submit("no_phonons")
        submit.assert_not_called()
        self.assertIn("Waiting on the phonons", out)
        self.assertIn("STO (phonons not finished)", out)

    def test_a_failed_stability_check_also_waits(self):
        submit, out = self._submit("unchecked")
        submit.assert_not_called()
        self.assertIn("STO (stability check failed", out)

    def test_they_can_be_included_on_purpose(self):
        submit, _ = self._submit("no_phonons", allow_unchecked=True)
        submit.assert_called_once()

    def test_the_verdict_comes_from_the_stability_record(self):
        self.assertEqual(sr.phonon_verdict(self.struct), "no_phonons")
        force_sets = self.phon / "FORCE_SETS"
        force_sets.write_text("forces")
        self.assertEqual(sr.phonon_verdict(self.struct), "unchecked")
        record = {"n_imaginary": 0, "min_freq": 0.1,
                  "force_sets_mtime": force_sets.stat().st_mtime}
        (self.phon / pp.PHONON_STABILITY_RECORD).write_text(json.dumps(record))
        self.assertEqual(sr.phonon_verdict(self.struct), "stable")
        record["n_imaginary"] = 3
        (self.phon / pp.PHONON_STABILITY_RECORD).write_text(json.dumps(record))
        self.assertEqual(sr.phonon_verdict(self.struct), "unstable")
        # forces written again since the check: it no longer counts
        os.utime(force_sets, (record["force_sets_mtime"] + 60,) * 2)
        self.assertEqual(sr.phonon_verdict(self.struct), "unchecked")

    def test_only_unchecked_structures_are_checked(self):
        (self.phon / "FORCE_SETS").write_text("forces")
        no_phonons = self.tmp / "MgO"
        no_phonons.mkdir()
        with mock.patch.object(wf, "find_opt_final", return_value=self.opt), \
                mock.patch.object(wf.phonopy_process, "harmonic_stability",
                                  return_value={"n_imaginary": 0}) as check:
            self.assertEqual(
                wf.refresh_stability([self.struct, no_phonons]), (["STO"], [])
            )
        check.assert_called_once_with(self.opt)

    def test_a_stable_structure_is_submitted_after_its_check(self):
        submit, out = self._submit("stable", checked=["STO"])
        submit.assert_called_once()
        self.assertIn("Phonon stability checked first for 1 structure(s): STO", out)

    def test_the_default_leaves_out_the_hse06_gap(self):
        self.assertNotIn("hybrid_gap", electrical.DEFAULT_PROPERTIES)
        self.assertEqual(
            wf.batch_electrical_submit.__defaults__[1], electrical.DEFAULT_PROPERTIES
        )


# ---------------------------------------------------------------------------
# menu prompts


class _Prompt(unittest.TestCase):
    def setUp(self):
        self.out = io.StringIO()
        for patcher in (
            mock.patch.object(prompts, "_use_toolkit", False),
            mock.patch("sys.stdout", self.out),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def answer(self, *values):
        queue = list(values)
        patcher = mock.patch("builtins.input", lambda prompt="": queue.pop(0))
        patcher.start()
        self.addCleanup(patcher.stop)


class ElectricalPromptTests(_Prompt):
    def test_enter_takes_all_but_the_hse06_gap(self):
        self.answer("")
        self.assertEqual(main._prompt_electrical_properties(),
                         electrical.DEFAULT_PROPERTIES)
        self.assertIn("all but the HSE06 gap", self.out.getvalue())

    def test_the_hse06_gap_on_request(self):
        key = str(electrical.PROPERTIES.index("hybrid_gap") + 1)
        self.answer(key)
        self.assertEqual(main._prompt_electrical_properties(), ("hybrid_gap",))

    def test_held_structures_are_left_out_on_enter(self):
        self.answer("", "")
        holds = {"X": "unstable", "Y": "no_phonons"}
        with mock.patch.object(main.workflow, "branch_b_holds", return_value=holds):
            self.assertEqual(main._ask_branch_b_holds(self.tmp_dir()), (False, False))
        self.assertIn("imaginary harmonic modes (X)", self.out.getvalue())
        self.assertIn("no phonon verdict yet (Y)", self.out.getvalue())

    def test_unchecked_structures_on_request(self):
        self.answer("y")
        holds = {"Y": "no_phonons"}
        with mock.patch.object(main.workflow, "branch_b_holds", return_value=holds):
            self.assertEqual(main._ask_branch_b_holds(self.tmp_dir()), (False, True))

    def test_no_question_when_every_structure_is_stable(self):
        with mock.patch.object(main.workflow, "branch_b_holds", return_value={}):
            self.assertEqual(main._ask_branch_b_holds(self.tmp_dir()), (False, False))
        self.assertEqual(self.out.getvalue(), "")

    def tmp_dir(self):
        return Path(tempfile.gettempdir())


class KappaTemperaturePromptTests(_Prompt):
    def test_defaults_check_the_ends_of_the_amset_grid(self):
        self.answer("", "")
        temp, checks = main._prompt_kappa_temperatures()
        t0, t1, _ = amset_runs.PROD_GRID.temperatures
        self.assertEqual(temp, 300.0)
        self.assertEqual(checks, sorted({300.0, float(t0), float(t1)}))

    def test_none_checks_only_the_table_temperature(self):
        self.answer("400", "none")
        self.assertEqual(main._prompt_kappa_temperatures(), (400.0, [400.0]))


class RetireKappaPromptTests(_Prompt):
    def test_asks_only_when_kappa_results_exist(self):
        due = [(Path("STO"), {"change": 0.08, "label": "k_12x12x12"})]
        with mock.patch.object(main.workflow, "born_rebuilds_due", return_value=due), \
                mock.patch("gogophono.phono3py_calcs.phono3py_process.kappa_results_exist",
                           return_value=False), \
                mock.patch.object(main, "find_opt_final", return_value=Path("opt")):
            self.assertTrue(main._ask_retire_kappa(Path(".")))

    def test_enter_moves_them_aside(self):
        due = [(Path("STO"), {"change": 0.08, "label": "k_12x12x12"})]
        self.answer("")
        with mock.patch.object(main.workflow, "born_rebuilds_due", return_value=due), \
                mock.patch("gogophono.phono3py_calcs.phono3py_process.kappa_results_exist",
                           return_value=True), \
                mock.patch.object(main, "find_opt_final", return_value=Path("opt")):
            self.assertTrue(main._ask_retire_kappa(Path(".")))
        self.assertIn("old_BORN_<time>", self.out.getvalue())

    def test_nothing_due(self):
        with mock.patch.object(main.workflow, "born_rebuilds_due", return_value=[]):
            self.assertIsNone(main._ask_retire_kappa(Path(".")))


class ClusterCheckTests(_Prompt):
    def test_the_convergence_setup_stops_before_any_work(self):
        from gogophono.io_menu import config

        self.answer("1", "", "q")  # 1 > 1, the pause, back out
        ask_dir = mock.Mock()
        with mock.patch.object(config, "get_config",
                               side_effect=RuntimeError("Could not detect system")), \
                mock.patch.object(main, "get_valid_dir", ask_dir), \
                mock.patch.object(main, "clear_screen"):
            main.workflow_convergence_menu()
        ask_dir.assert_not_called()
        self.assertIn("ERROR: Could not detect system", self.out.getvalue())
        self.assertIn("Nothing was set up", self.out.getvalue())

    def test_the_error_says_how_to_add_the_cluster(self):
        from gogophono.io_menu import config

        with mock.patch.object(config.socket, "gethostname",
                               return_value="login1.mycluster.ac.uk"):
            with self.assertRaises(RuntimeError) as caught:
                config.detect_system({"csf3": {}})
        message = str(caught.exception)
        self.assertIn("GENERIC_SLURM", message)
        self.assertIn("login1, mycluster, ac, uk", message)


# ---------------------------------------------------------------------------
# the magnetic note


class MagneticNoteTests(_Tmp):
    def standardise(self, elements):
        record = {"magnetic": None, "magnetic_elements": elements}
        poscar = self.struct / "POSCAR"
        poscar.write_text("x")
        with mock.patch.object(wf.symmetry, "prepare_structure",
                               return_value=(record, False)), \
                mock.patch("sys.stdout", io.StringIO()) as out:
            wf.standardise_structures([poscar])
        return out.getvalue()

    def test_titanium_alone_is_said_to_be_usually_non_magnetic(self):
        out = self.standardise(["Ti"])
        self.assertIn("contain magnetic elements", out)
        self.assertIn("usually non-magnetic", out)

    def test_iron_gets_only_the_screen_note(self):
        out = self.standardise(["Fe", "Ti"])
        self.assertIn("contain magnetic elements", out)
        self.assertNotIn("usually non-magnetic", out)


if __name__ == "__main__":
    unittest.main()
