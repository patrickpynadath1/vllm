# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Hopper (SM90) FA4 wheel patch for native zero-overhead RES attention.

vLLM 0.29.0 ships ``vllm_flash_attn.cute.{flash_fwd_sm90,mask}`` inside the
prebuilt CUDA 12.9 wheel rather than this repository's Python source tree.
Without this patch, RES on Hopper automatically falls back to FA4's
``mm_prefix_mask_mod`` (or ``TRITON_ATTN``). Applying this idempotent patch
enables three SM90 FA4 improvements:

1. Avoid resetting KV block ranges to the full sequence on sliding-window
   ``dynamic_causal`` layers (speeds up both Stock DiffusionGemma and RES).
2. Keep ``mask_mod`` active on sliding-window layers by passing
   ``mask_local=self.is_local and self.mask_mod is None``.
3. Extend native R2P ``dynamic_causal`` from ``{0=bidir, 1=causal}`` to
   ``{0=bidir, 1=all-causal, 2+m=first m rows causal & suffix bidir}`` so RES
   runs the same zero-overhead R2P kernel as Stock DiffusionGemma.

Usage:
    python tools/patch_fa4_sm90_res.py          # apply in-place (idempotent)
    python tools/patch_fa4_sm90_res.py --check  # exit 0 if already patched
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

PATCHES: tuple[tuple[str, str, str, int], ...] = (
    (
        "vllm_flash_attn/cute/flash_fwd_sm90.py",
        (
            "                    if const_expr(self._mDynamicCausal is not None):\n"
            "                        psc_producer = self._mDynamicCausal[batch_idx]\n"
        ),
        (
            "                    if const_expr(\n"
            "                        self._mDynamicCausal is not None"
            " and not self.is_local\n"
            "                    ):\n"
            "                        psc_producer = self._mDynamicCausal[batch_idx]\n"
        ),
        1,
    ),
    (
        "vllm_flash_attn/cute/flash_fwd_sm90.py",
        (
            "            if const_expr(self._mDynamicCausal is not None):\n"
            "                # Per-sequence causal: psc == 0 means this sequence"
            " is processed\n"
        ),
        (
            "            if const_expr(\n"
            "                self._mDynamicCausal is not None and not self.is_local\n"
            "            ):\n"
            "                # Per-sequence causal: psc == 0 means this sequence"
            " is processed\n"
        ),
        1,
    ),
    (
        "vllm_flash_attn/cute/flash_fwd_sm90.py",
        "                mask_local=self.is_local,\n",
        "                mask_local=self.is_local and self.mask_mod is None,\n",
        1,
    ),
    (
        "vllm_flash_attn/cute/mask.py",
        (
            "                        if const_expr(self.dynamic_causal is not None):\n"
            "                            col_limit_right = (\n"
            "                                col_limit_right if self.dynamic_causal"
            " else seqlenk_col_limit\n"
            "                            )\n"
        ),
        (
            "                        if const_expr(self.dynamic_causal is not None):\n"
            "                            row_is_causal = (\n"
            "                                (self.dynamic_causal == 1)\n"
            "                                | (row_idx < self.dynamic_causal - 2)\n"
            "                            )\n"
            "                            col_limit_right = (\n"
            "                                col_limit_right if row_is_causal"
            " else seqlenk_col_limit\n"
            "                            )\n"
        ),
        1,
    ),
    (
        "vllm_flash_attn/cute/mask.py",
        (
            "                        if const_expr(self.dynamic_causal is not None):\n"
            "                            col_limit_right = (\n"
            "                                row_idx + causal_row_offset\n"
            "                                if self.dynamic_causal\n"
            "                                else col_limit_right\n"
            "                            )\n"
        ),
        (
            "                        if const_expr(self.dynamic_causal is not None):\n"
            "                            row_is_causal = (\n"
            "                                (self.dynamic_causal == 1)\n"
            "                                | (row_idx < self.dynamic_causal - 2)\n"
            "                            )\n"
            "                            col_limit_right = (\n"
            "                                row_idx + causal_row_offset\n"
            "                                if row_is_causal\n"
            "                                else col_limit_right\n"
            "                            )\n"
        ),
        1,
    ),
    (
        "vllm_flash_attn/cute/flash_fwd_sm90.py",
        "if not psc_producer:\n",
        "if psc_producer != 1:\n",
        1,
    ),
    (
        "vllm_flash_attn/cute/flash_fwd_sm90.py",
        "if not psc:\n",
        "if psc != 1:\n",
        2,
    ),
)


def _vllm_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.origin:
        raise RuntimeError("vllm is not installed in the active Python environment")
    return Path(spec.origin).parent


def apply_patches(*, check_only: bool = False) -> bool:
    root = _vllm_root()
    already_patched = True
    touched: set[Path] = set()
    for rel, old, new, expected in PATCHES:
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(
                f"Expected bundled FA4 file {path} not found; "
                "install the vLLM 0.29.0+cu129 wheel first."
            )
        text = path.read_text()
        if new in text and old not in text:
            continue
        already_patched = False
        if check_only:
            continue
        count = text.count(old)
        if count != expected:
            raise RuntimeError(
                f"{rel}: expected {expected} match(es) of {old.splitlines()[0]!r}, "
                f"found {count}"
            )
        path.write_text(text.replace(old, new))
        touched.add(path)
        print(f"patched {rel} ({count}x)")
    if not check_only:
        for path in touched:
            pycache = path.parent / "__pycache__"
            if pycache.exists():
                for pyc in pycache.glob(f"{path.stem}.*.pyc"):
                    pyc.unlink()
    return already_patched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify whether the SM90 FA4 R2P patch is already applied.",
    )
    args = parser.parse_args()
    already = apply_patches(check_only=args.check)
    if args.check:
        print("patched" if already else "unpatched")
        return 0 if already else 1
    if already:
        print("SM90 FA4 R2P patch already applied.")
    else:
        print("SM90 FA4 R2P patch applied successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
