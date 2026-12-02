"""Full-screen terminal interface of dolphin2mintpy (``dolphin2mintpy`` or ``dolphin2mintpy tui``).

Built with Textual; it needs only a terminal, so it works over SSH and on a cluster login node.
:func:`run_tui` returns the exit status: 0 done, 1 the validation found a FAIL, 2 error,
3 outputs exist, 130 interrupted.
"""

from __future__ import annotations

import os
import sys

__all__ = ["run_tui"]


def run_tui(start_dir=None, *, show_start: bool = True) -> int:
    """Start the interface in the current terminal and return the exit status."""
    from dolphin2mintpy.tui.app import EXIT_INTERRUPTED, Dolphin2MintPyApp

    app = Dolphin2MintPyApp(start_dir, show_start=show_start)
    try:
        app.run()
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED
    code = int(app.return_code or 0)
    if app.phase == "running":
        # The user left during a run. The worker thread cannot be stopped; leave the process
        # at once so that it is not torn down while it writes (load stages its files, so no
        # half-written output replaces an earlier one).
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code
