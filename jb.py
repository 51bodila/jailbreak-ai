#!/usr/bin/env python3
"""ajb: remove the refusals from an open-weight model on your own computer.

Run:  python jb.py Qwen/Qwen3-1.7B
      python jb.py --help
"""
import os
import sys

if sys.version_info < (3, 9):
    sys.stderr.write("ajb needs Python 3.9 or newer (this is %d.%d).\n" % sys.version_info[:2])
    sys.exit(1)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ajb.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
