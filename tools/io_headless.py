# SPDX-License-Identifier: GPL-3.0-or-later
"""Run InsideOut without the UI:  blender -b [file.blend] --python tools/io_headless.py -- <command> ...

Uses this checkout of the add-on (not an installed copy). See insideout/cli.py for commands."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import insideout  # noqa: E402

insideout.register()
from insideout import cli  # noqa: E402

try:
    cli.main()
except SystemExit as e:
    if e.code not in (0, None):
        print("INSIDEOUT ERROR", e, file=sys.stderr)
        sys.exit(1)
