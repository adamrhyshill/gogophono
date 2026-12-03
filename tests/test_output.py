import io
import os
import unittest
from unittest import mock

from gogophono.io_menu import output


class _Tty(io.StringIO):
    def isatty(self):
        return True


class OkTests(unittest.TestCase):
    def test_green_on_a_terminal(self):
        stream = _Tty()
        with mock.patch("sys.stdout", stream), mock.patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("NO_COLOR", None)
            output.ok("No overlapping atoms found.")
        self.assertEqual(
            stream.getvalue(), "\033[32mNo overlapping atoms found.\033[0m\n"
        )

    def test_plain_when_not_a_terminal(self):
        stream = io.StringIO()
        with mock.patch("sys.stdout", stream):
            output.ok("passed")
        self.assertEqual(stream.getvalue(), "passed\n")

    def test_no_color_turns_it_off(self):
        stream = _Tty()
        with mock.patch("sys.stdout", stream), mock.patch.dict(
            os.environ, {"NO_COLOR": "1"}
        ):
            output.ok("passed")
        self.assertEqual(stream.getvalue(), "passed\n")


if __name__ == "__main__":
    unittest.main()
