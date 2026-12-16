"""Menu prompts: clearing the menu once an option is chosen, and backing out
of an option with Esc (Cancelled) without leaving anything behind, and
quitting from anywhere with Ctrl+C (Quit).

prompt_toolkit is switched off so every question goes through input(), which
is replaced with a scripted list of answers. Exceptions in that list are
raised instead: Cancelled stands in for Esc (prompt_toolkit raises it from the
key binding, which input() has none of), KeyboardInterrupt for Ctrl+C.
"""

import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gogophono.io_menu import prompts
from gogophono.tools import common_file_conversion

# importing main loads (and on a fresh install copies) the user's workflow
# config and VASP input templates; keep the tests away from the real home directory
with mock.patch("gogophono.io_menu.config.load_workflow_config"),         mock.patch("gogophono.io_menu.config.ensure_user_templates"):
    from gogophono import main

EXAMPLES = Path(main.__file__).parent / "examples" / "batch_test"
# a readable structure for the conversion stand-ins: the batch setup
# symmetrises every structure before the job-resource question
MGO_POSCAR = """MgO
1.0
0.0 2.106 2.106
2.106 0.0 2.106
2.106 2.106 0.0
Mg O
1 1
Direct
0.0 0.0 0.0
0.5 0.5 0.5
"""


def _answers(*values):
    """input() stand-in: returns each value in turn, raising any exception."""
    queue = list(values)

    def fake_input(prompt=""):
        value = queue.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value

    return fake_input


class PromptTestCase(unittest.TestCase):
    def setUp(self):
        self.out = io.StringIO()
        self.clear = mock.Mock()
        for patcher in (
            mock.patch.object(prompts, "_use_toolkit", False),
            mock.patch.object(prompts, "clear_screen", self.clear),
            mock.patch.object(main, "clear_screen", self.clear),
            mock.patch("sys.stdout", self.out),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def answer(self, *values):
        patcher = mock.patch("builtins.input", _answers(*values))
        patcher.start()
        self.addCleanup(patcher.stop)


class AskTests(PromptTestCase):
    def test_ctrl_c_raises_quit(self):
        self.answer(KeyboardInterrupt())
        with self.assertRaises(prompts.Quit):
            prompts.ask("Question: ")

    def test_cancelled_is_not_swallowed_by_except_exception(self):
        # the batch loops catch Exception per structure and carry on; a cancel
        # must get past them
        self.assertFalse(issubclass(prompts.Cancelled, Exception))

    def test_esc_at_pause_just_continues_but_ctrl_c_quits(self):
        self.answer(prompts.Cancelled(), KeyboardInterrupt())
        prompts.pause()  # no exception
        with self.assertRaises(prompts.Quit):
            prompts.pause()


class MenuChoiceTests(PromptTestCase):
    def _menu(self):
        prompts.menu_title("Demo Menu")
        prompts.item("1. Do a thing")
        prompts.item(f"2. Toggle (currently {True})")
        prompts.item("\nq. Back to main menu")

    def test_known_option_clears_the_menu_and_names_it(self):
        self._menu()
        self.answer("1")
        self.assertEqual(prompts.menu_choice("Choose: "), "1")
        self.clear.assert_called_once()
        self.assertIn("--- Demo Menu > Do a thing ---", self.out.getvalue())
        self.assertIn("Esc", self.out.getvalue())

    def test_back_and_unknown_keys_leave_the_screen_alone(self):
        self._menu()
        self.answer("q", "9")
        self.assertEqual(prompts.menu_choice("Choose: "), "q")
        self.assertEqual(prompts.menu_choice("Choose: "), "9")
        self.clear.assert_not_called()

    def test_esc_at_a_menu_goes_back_and_ctrl_c_quits(self):
        self._menu()
        self.answer(prompts.Cancelled(), KeyboardInterrupt())
        self.assertEqual(prompts.menu_choice("Choose: "), "q")
        with self.assertRaises(prompts.Quit):
            prompts.menu_choice("Choose: ")

    def test_top_level_menu_redraws_on_esc(self):
        self._menu()
        self.answer(prompts.Cancelled())
        self.assertEqual(prompts.menu_choice("Choose: ", back=None), "")


class CancellableTests(PromptTestCase):
    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_cancel_reverses_what_the_option_created(self):
        made_dir = self.tmp / "made"
        made_dir.mkdir()
        (made_dir / "POSCAR").write_text("x")
        made_file = self.tmp / "POSCAR"
        made_file.write_text("x")
        self.answer("")  # the pause after listing what was undone
        with prompts.cancellable():
            prompts.undo_created([made_dir, made_file])
            raise prompts.Cancelled()
        self.assertFalse(made_dir.exists())
        self.assertFalse(made_file.exists())
        self.assertIn(f"removed {made_dir}", self.out.getvalue())

    def test_a_finished_option_keeps_its_changes(self):
        made = self.tmp / "POSCAR"
        made.write_text("x")
        with prompts.cancellable():
            prompts.undo_created([made])
        self.assertTrue(made.exists())

    def test_undo_belongs_to_the_innermost_option(self):
        outer = self.tmp / "outer"
        outer.write_text("x")
        inner = self.tmp / "inner"
        inner.write_text("x")
        self.answer("")
        with prompts.cancellable():
            prompts.undo_created([outer])
            # a sub-menu's option cancelled: only its own change is reversed
            with prompts.cancellable():
                prompts.undo_created([inner])
                raise prompts.Cancelled()
        self.assertFalse(inner.exists())
        self.assertTrue(outer.exists())

    def test_quit_at_a_question_reverses_then_carries_on_up(self):
        made = self.tmp / "POSCAR"
        made.write_text("x")
        with self.assertRaises(prompts.Quit):
            with prompts.cancellable():
                prompts.undo_created([made])
                raise prompts.Quit()
        self.assertFalse(made.exists())
        self.assertIn("Quitting - reversing", self.out.getvalue())

    def test_ctrl_c_while_running_undoes_nothing(self):
        # mid-run, a folder the option made may already have a job queued
        made = self.tmp / "POSCAR"
        made.write_text("x")
        with self.assertRaises(KeyboardInterrupt):
            with prompts.cancellable():
                prompts.undo_created([made])
                raise KeyboardInterrupt()
        self.assertTrue(made.exists())

    def test_an_error_in_an_option_returns_to_the_menu(self):
        # e.g. a host not in workflow_config.yaml: report it, keep the
        # session, and undo nothing (the option may have queued jobs)
        made = self.tmp / "POSCAR"
        made.write_text("x")
        self.answer("")  # the pause after the error
        with prompts.cancellable():
            prompts.undo_created([made])
            raise RuntimeError("Could not detect system from hostname 'x'")
        self.assertTrue(made.exists())
        self.assertIn(
            "ERROR: this option stopped - RuntimeError: Could not detect system",
            self.out.getvalue(),
        )

    def test_on_cancel_outside_a_menu_is_a_no_op(self):
        prompts.on_cancel(lambda: self.fail("should not run"), "nothing")


class MenuCancelTests(PromptTestCase):
    """Cancelling real menu options part-way leaves no files behind."""

    def setUp(self):
        super().setUp()
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def test_batch_convergence_cancel_removes_the_converted_structures(self):
        (self.tmp / "foo.cif").write_text("data_foo\n")

        # stand-in for the real cif->vasp conversion, as in test_gas_workflow
        def fake_conversion(batch=False, file_path="", fmt_in="", fmt_out="", **kwargs):
            Path(file_path).with_name("POSCAR").write_text(MGO_POSCAR)

        submit = mock.Mock()
        with mock.patch.object(
            common_file_conversion, "conversion", fake_conversion
        ), mock.patch.object(main.workflow, "POSCAR_convert_batch", submit), \
                mock.patch.object(main, "_cluster_ready", return_value=True):
            self.answer(
                "1",  # set up & submit convergence tests
                str(self.tmp),  # folder of CIFs
                prompts.Cancelled(),  # Esc at the job-resource question
                "",  # pause after the undo report
                "q",  # back out of the menu
            )
            main.workflow_convergence_menu()

        submit.assert_not_called()
        self.assertFalse((self.tmp / "foo").exists())
        self.assertTrue((self.tmp / "foo.cif").exists())

    def test_convergence_setup_cancel_writes_no_poscar(self):
        cif = self.tmp / "MgO.cif"
        shutil.copy(EXAMPLES / "MgO.cif", cif)
        setup = mock.Mock()
        with mock.patch.object(main, "conv_setup", setup):
            self.answer(
                "1",  # set up convergence calculation
                str(cif),
                prompts.Cancelled(),  # Esc at the job-resource question
                "q",
            )
            main.convergence_menu()
        setup.assert_not_called()
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["MgO.cif"])

    def test_ctrl_c_deep_in_the_menus_exits_the_program(self):
        (self.tmp / "foo.cif").write_text("data_foo\n")

        def fake_conversion(batch=False, file_path="", fmt_in="", fmt_out="", **kwargs):
            Path(file_path).with_name("POSCAR").write_text(MGO_POSCAR)

        with mock.patch.object(
            common_file_conversion, "conversion", fake_conversion
        ), mock.patch.object(main.output, "set_silent"), \
                mock.patch.object(main, "_cluster_ready", return_value=True):
            self.answer(
                "w",  # workflow menu
                "1",  # batch convergence
                "1",  # set up & submit convergence tests
                str(self.tmp),
                KeyboardInterrupt(),  # Ctrl+C at the job-resource question
            )
            main.main()  # returns: no traceback, no menus left to back out of
        self.assertIn("Exiting program.", self.out.getvalue())
        # the converted structure was reversed on the way out
        self.assertFalse((self.tmp / "foo").exists())

    def test_batch_threshold_settings_survive_a_cancel(self):
        calc = mock.Mock()
        with mock.patch.object(main.workflow, "batch_convergence_param_calc", calc):
            self.answer(
                "2",
                str(self.tmp),
                "n",  # safe mode off (default is on)
                "y",  # override the k-point threshold
                "5",
                "y",  # override the cutoff threshold...
                prompts.Cancelled(),  # ...then Esc instead of giving it
                "2",  # run again, taking the remembered settings
                str(self.tmp),
                "y",
                "n",
                "n",
                "",  # pause
                "q",
            )
            main.workflow_convergence_menu()
        calc.assert_called_once()
        _, safe_mode, threshold_cut, threshold_k = calc.call_args.args
        self.assertTrue(safe_mode)
        self.assertEqual(threshold_k, main.defaults.THRESHOLD_K)
        self.assertEqual(threshold_cut, main.defaults.THRESHOLD_CUT)


class PartialCollectPromptTests(PromptTestCase):
    """Before a batch collect: asked only when some runs are unfinished, and
    Enter keeps them held back."""

    def ask(self, unfinished):
        with mock.patch.object(
            main.workflow, "unfinished_collects", return_value=unfinished
        ):
            return main._ask_allow_partial(Path("."), "kappa")

    def test_no_question_when_everything_has_finished(self):
        self.answer()  # any question would run out of answers
        self.assertFalse(self.ask([]))

    def test_enter_holds_them_back(self):
        self.answer("")
        self.assertFalse(self.ask([("alpha", "1 submitted mesh(es) without a result")]))
        self.assertIn("alpha: 1 submitted mesh(es)", self.out.getvalue())

    def test_y_includes_them(self):
        self.answer("y")
        self.assertTrue(self.ask([("alpha", "1 submitted mesh(es) without a result")]))

    def test_safe_mode_defaults_on(self):
        self.answer("")
        self.assertTrue(main.get_confirm("Use safe mode? (Y/n): ", default=True))
        self.answer("x", "n")  # anything else is asked again
        self.assertFalse(main.get_confirm("Use safe mode? (Y/n): ", default=True))


if __name__ == "__main__":
    unittest.main()
