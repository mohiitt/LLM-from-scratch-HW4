#!/usr/bin/env python3
"""One-task entrypoint for HW4: compression. Stops after stage analysis and reviewer evidence ZIP."""
from pathlib import Path
import os
import sys

if __name__ == '__main__':
    entry = Path(__file__).with_name('hw4.py')
    os.execv(sys.executable, [sys.executable, str(entry), 'run', 'compression', *sys.argv[1:]])
