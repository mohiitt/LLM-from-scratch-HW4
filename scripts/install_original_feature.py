#!/usr/bin/env python3
"""Fail-closed patch for a new per-token residual centering feature.

Modifies exactly three upstream nanolm source files, after taking backups.
The new switch defaults False and is tested for causal masking and behavior change.
"""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path

MARKER = 'HW4_ORIGINAL_RESIDUAL_CENTER_V1'


def checked_replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if MARKER in text:
        print('[feature] already installed:', path)
        return
    if text.count(old) != 1:
        raise RuntimeError(f'Anchor mismatch in {path}: expected once, found {text.count(old)}. STOP; inspect upstream version.')
    backup = path.with_name(path.name + '.hw4_original.bak')
    if not backup.exists():
        shutil.copy2(path, backup)
    path.write_text(text.replace(old, new, 1))
    print('[feature] patched', path, '| backup:', backup)


def install(llm: Path) -> None:
    p = llm / 'nanolm'
    for path in [p/'config.py', p/'models/gpt.py', p/'tests/test_nanolm.py']:
        if not path.is_file():
            raise FileNotFoundError(path)
    checked_replace(
        p / 'config.py',
        '    attn_gate: bool = False              # per-head sigmoid gate on the attention output\n',
        '    attn_gate: bool = False              # per-head sigmoid gate on the attention output\n'
        '    residual_center: bool = False       # HW4_ORIGINAL_RESIDUAL_CENTER_V1: center token residual before blocks\n',
    )
    checked_replace(
        p / 'models/gpt.py',
        '        x = self.drop(x)\n        x0, v0 = x, None\n',
        '        x = self.drop(x)\n'
        '        # HW4_ORIGINAL_RESIDUAL_CENTER_V1: causal, per-token, parameter-free projection.\n'
        '        if self.cfg.residual_center:\n'
        '            x = x - x.mean(dim=-1, keepdim=True)\n'
        '        x0, v0 = x, None\n',
    )
    checked_replace(
        p / 'tests/test_nanolm.py',
        '    "recurrence": dict(recur_layers=[1, 2], recur_times=2),\n',
        '    "recurrence": dict(recur_layers=[1, 2], recur_times=2),\n'
        '    "residual_center": dict(residual_center=True),  # HW4_ORIGINAL_RESIDUAL_CENTER_V1\n',
    )
    # Separate explicit causality AND switch-effect test.
    testfile = p / 'tests/test_nanolm.py'
    text = testfile.read_text()
    tag = 'def test_hw4_residual_center_changes_outputs_without_future_leakage():'
    if tag not in text:
        text += '''\n\ndef test_hw4_residual_center_changes_outputs_without_future_leakage():\n    """HW4_ORIGINAL_RESIDUAL_CENTER_V1: new key must matter but cannot read future tokens."""\n    torch.manual_seed(19)\n    plain = build_model(small_cfg()).eval()\n    centered = build_model(small_cfg(residual_center=True)).eval()\n    centered.load_state_dict(plain.state_dict())\n    x = torch.randint(0, 97, (2, 24))\n    future = x.clone()\n    future[:, 15:] = torch.randint(0, 97, (2, 9))\n    with torch.no_grad():\n        y_plain = plain(x)\n        y_center = centered(x)\n        y_future = centered(future)\n    assert torch.allclose(y_center[:, :15], y_future[:, :15], atol=1e-5)\n    assert not torch.allclose(y_center, y_plain, atol=1e-6), "new config key had no effect"\n'''
        testfile.write_text(text)
        print('[feature] added explicit behavioral causality test')
    print('[feature] run: python -m pytest nanolm/tests/test_nanolm.py -q')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nanolm-dir', type=Path, required=True)
    args = ap.parse_args()
    install(args.nanolm_dir.expanduser().resolve())


if __name__ == '__main__':
    main()
