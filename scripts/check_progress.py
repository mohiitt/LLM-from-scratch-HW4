#!/usr/bin/env python3
"""Read local supervisor heartbeat and stage completion. No network/LLM scheduler."""
from pathlib import Path
import os
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hw4
if __name__ == '__main__':
    hw4.status()
