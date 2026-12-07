#!/usr/bin/env python3
"""Bundle audit-friendly evidence only, with no checkpoints/datasets."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hw4
if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=hw4.STAGES)
    p.add_argument('--include-logs',action='store_true')
    a=p.parse_args()
    hw4.reviewer_zip(a.stage,a.include_logs)
