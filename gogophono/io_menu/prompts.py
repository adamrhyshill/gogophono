"""Interactive prompts shared by the menus.

Three things live here so every menu behaves the same way:

* :func:`ask` - the one line reader every question goes through. Pressing Esc
  at any question raises :class:`Cancelled` (back one step); Ctrl+C raises
  :class:`Quit` (leave the program, from however deep in the menus).
* :func:`menu_title` / :func:`item` / :func:`menu_choice` - menus register their
  options as they print them, so once one is chosen the menu can be cleared off
  the screen and replaced by a heading naming the option.
* :func:`cancellable` / :func:`on_cancel` - the menu wraps the chosen option in
  ``with cancellable():``. A :class:`Cancelled` raised anywhere inside it is
  caught there, anything the option registered with :func:`on_cancel` is
  reversed, and the menu is redrawn as it was. A :class:`Quit` is reversed the
  same way, then carries on up to ``main()``, which exits.

Options are written to ask every question before they change anything, so a
cancel usually has nothing to undo. Where a step genuinely has to run between
questions (e.g. converting CIFs to find out whether there is anything to
submit), it registers how to reverse itself with :func:`on_cancel`.
"""

import contextlib
import os
import shutil
import sys
import traceback
from pathlib import Path

from art import tprint

CANCEL_HINT = "Esc at any question: cancel and return to the menu. Ctrl+C: quit."


class Cancelled(BaseException):
    """The user pressed Esc at a question: back out to the menu.

    A BaseException, like KeyboardInterrupt, so the broad ``except Exception``
    handlers in the batch loops never swallow it and carry on.
    """

    def __init__(self):
        super().__init__("cancelled")


class Quit(KeyboardInterrupt):
    """The user pressed Ctrl+C at a question: leave the program.

    Kept apart from a Ctrl+C that lands while an option is running (a plain
    KeyboardInterrupt), because only at a question is it safe to reverse what
    the option had done - mid-run, a folder it made may already have a job in
    the queue. Both end the program; see ``main()``.
    """


# ---------------------------------------------------------------- reading input

# None until first use; False once prompt_toolkit has proved unusable here (no
# terminal, or a Windows console it cannot drive), after which plain input()
# is used - Ctrl+C still cancels, Esc does not.
_use_toolkit = None
_key_bindings = None
# how long a lone Esc waits to be sure it is not the start of an arrow-key
# sequence (prompt_toolkit's default is 0.5 s, which feels sluggish)
_ESC_TIMEOUT = 0.1


def _toolkit_available():
    global _use_toolkit
    if _use_toolkit is None:
        _use_toolkit = bool(sys.stdin.isatty() and sys.stdout.isatty())
    return _use_toolkit


def _bindings():
    global _key_bindings
    if _key_bindings is None:
        from prompt_toolkit.key_binding import KeyBindings

        _key_bindings = KeyBindings()

        @_key_bindings.add("escape", eager=True)
        def _cancel(event):
            event.app.exit(exception=Cancelled())

    return _key_bindings


def ask(message="", completer=None):
    """Read one line of input; Esc raises :class:`Cancelled`, Ctrl+C :class:`Quit`.

    ``completer`` is a prompt_toolkit completer (e.g. for file paths).
    """
    global _use_toolkit
    # a question ends the screen clear_screen started recording, and the
    # prompt must see the real stdout
    _stop_recording()
    if _toolkit_available():
        from prompt_toolkit import PromptSession

        try:
            session = PromptSession(key_bindings=_bindings())
            session.app.ttimeoutlen = _ESC_TIMEOUT
            return session.prompt(message, completer=completer)
        except KeyboardInterrupt:
            raise Quit() from None
        except Exception as exc:
            # e.g. Git Bash's mintty on Windows has no console prompt_toolkit
            # can draw on; fall back to plain input() from now on
            if type(exc).__name__ != "NoConsoleScreenBufferError":
                raise
            _use_toolkit = False
    try:
        return input(message)
    except KeyboardInterrupt:
        raise Quit() from None


def pause():
    """Wait for Enter so the user can read the output before the screen clears.

    The option has already finished by now, so Esc here just continues
    (Ctrl+C still quits).
    """
    try:
        ask("Press Enter to continue...")
    except Cancelled:
        pass


# ----------------------------------------------------------------- menu screens

def _clear():
    # "cls" on Windows, "clear" on macOS/Linux
    os.system("cls" if os.name == "nt" else "clear")


class _ScreenRecorder:
    """Passes writes to the real stdout and keeps a copy of them."""

    # a screen longer than this is no menu; stop keeping it
    LIMIT = 50000

    def __init__(self, real):
        self.real = real
        self.parts = []
        self.size = 0

    def write(self, text):
        if self.size <= self.LIMIT:
            self.parts.append(text)
            self.size += len(text)
        return self.real.write(text)

    def flush(self):
        return self.real.flush()

    def __getattr__(self, name):
        return getattr(self.real, name)


# what clear_screen recorded of the last screen, kept once the next question
# ends the recording, with the title of the menu drawn on it: the menu
# menu_choice redraws after a global key
_recorder = None
_last_screen = None


def _stop_recording():
    """Stop recording the screen; keep what was recorded for a redraw."""
    global _recorder, _last_screen
    if _recorder is None:
        return
    if sys.stdout is _recorder:
        sys.stdout = _recorder.real
    if _recorder.size <= _ScreenRecorder.LIMIT:
        _last_screen = (_menu["title"], "".join(_recorder.parts))
    _recorder = None


def clear_screen(record=True):
    """Clear the terminal and print the banner.

    What is printed from here to the next question (a menu, drawn by its loop)
    is recorded, so :func:`menu_choice` can draw the menu again after a global
    key's output.
    """
    global _recorder, _last_screen
    _stop_recording()
    _last_screen = None
    _clear()
    if record:
        _recorder = _ScreenRecorder(sys.stdout)
        sys.stdout = _recorder
    tprint("GoGoPhono", font="small")


# the options of the menu currently on screen: title, and key -> label
_menu = {"title": "", "items": {}}


def menu_title(title, show=True):
    """Start a new menu screen: forget the last menu's options, print the title."""
    _menu["title"] = title
    _menu["items"] = {}
    if show:
        print(f"\n--- {title} ---")


def section(title):
    """Print a heading that groups the menu options below it."""
    print(f"\n {title}:")


def item(text):
    """Print a menu option line such as ``"3. Plot curves"`` and register it.

    The text is printed exactly as given (leading/trailing newlines included);
    the key is what comes before the first ``". "``.
    """
    print(text)
    key, sep, label = text.strip().partition(". ")
    if sep:
        register(key, label)


def register(key, label):
    """Register an option the menu printed some other way (e.g. in columns)."""
    _menu["items"][key.strip().lower()] = label.strip()


# keys that work in every menu: key -> function run in place, under the menu.
# Set by the program (see main.py) so this module needs nothing above it.
_global_keys = {}


def register_global_key(key, action):
    """Make ``key`` run ``action`` from any menu, unless that menu uses it."""
    _global_keys[key.strip().lower()] = action


def menu_choice(message, back="q"):
    """Read a menu choice; once a known option is picked, clear the menu away.

    The menu is replaced by a heading naming the option, so the option's
    questions and output start on a clean screen. Esc returns ``back`` (go
    back, like typing it); pass ``back=None`` for the top-level menu, where
    Esc just redraws. Ctrl+C (:class:`Quit`) always propagates, to quit.

    A global key (:func:`register_global_key`) that the menu does not use runs
    its action below the menu; once its output is read (Enter), the menu is
    drawn again on a clear screen and the question asked again, so repeated
    uses never pile up below it.
    """
    while True:
        try:
            choice = ask(message).strip().lower()
        except Cancelled:
            return "" if back is None else back
        # the menu as drawn, recorded by clear_screen and kept by ask (only
        # if it is this menu's screen)
        screen = None
        if _last_screen is not None and _last_screen[0] == _menu["title"]:
            screen = _last_screen[1]
        action = _global_keys.get(choice)
        if action is None or choice in _menu["items"] or choice == back:
            break
        print()
        try:
            action()
            print()
            ask("Press Enter to return to the menu...")
        except Cancelled:
            pass
        if screen is not None:
            _clear()
            sys.stdout.write(screen)
            sys.stdout.flush()
    label = _menu["items"].get(choice)
    if label is not None and choice != back:
        clear_screen(record=False)
        print(f"\n--- {_menu['title']} > {label} ---")
        print(f"({CANCEL_HINT})\n")
    return choice


# ------------------------------------------------------------- cancel and undo

# one list of (description, undo function) per active cancellable() block;
# nested menus push their own, so an undo belongs to the innermost option
_undo_stack = []


def on_cancel(undo, description):
    """Register how to reverse a change, should the current option be cancelled.

    No-op outside a :func:`cancellable` block (e.g. in tests or batch scripts).
    """
    if _undo_stack:
        _undo_stack[-1].append((description, undo))


def undo_created(paths):
    """Register the removal of files/folders that the current option created."""
    for path in paths:
        path = Path(path)
        if path.is_dir():
            on_cancel(lambda p=path: shutil.rmtree(p), f"removed {path}")
        else:
            on_cancel(lambda p=path: p.unlink(missing_ok=True), f"removed {path}")


@contextlib.contextmanager
def cancellable():
    """Run a menu option so that Esc at any of its questions backs out cleanly.

    On :class:`Cancelled` the registered undo steps run (most recent first) and
    control returns to the menu loop, which redraws the menu. When there was
    something to undo, what was reversed is shown first. On :class:`Quit` the
    same steps run, then it carries on up so the program exits. A Ctrl+C while
    the option is running (not at a question) undoes nothing: by then its
    changes may already be in use, e.g. folders with jobs in the queue.

    An error inside the option (an unregistered host, an unreadable file, a
    bug) is shown in full and the menu comes back, rather than ending the
    session. Nothing is undone, for the same reason as a Ctrl+C mid-run.
    """
    undo = []
    _undo_stack.append(undo)
    try:
        yield
    except Cancelled:
        if undo:
            _reverse(undo, "Cancelled")
            pause()
    except Quit:
        if undo:
            _reverse(undo, "Quitting")
        raise
    except Exception as exc:
        traceback.print_exc()
        print(f"\nERROR: this option stopped - {type(exc).__name__}: {exc}")
        pause()
    finally:
        _undo_stack.pop()


def _reverse(undo, why):
    """Run the undo steps, most recent first, saying what each reversed."""
    print(f"\n{why} - reversing what this option had already done:")
    for description, step in reversed(undo):
        try:
            step()
            print(f"  {description}")
        except OSError as exc:
            print(f"  FAILED: {description} ({exc})")
    undo.clear()
