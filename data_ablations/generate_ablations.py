#!/usr/bin/env python3
"""Render per-mix copies of recipe_qwen3_1p7b.py + slurm_script.sh.

Discovers every directory under /data/data-ablations/ and writes
data_ablations/<mix>/{recipe_qwen3_1p7b.py, slurm_script.sh} with
__MIX_NAME__ and __NODELIST__ substituted. Idempotent — re-run after
editing the templates, when new mixes appear, or to push a new
NODELIST through to all rendered slurm scripts.
"""
from pathlib import Path

ABLATIONS_ROOT = Path("/data/data-ablations")
SCRIPT_DIR = Path(__file__).resolve().parent
TEMPLATES = ("recipe_qwen3_1p7b.py", "slurm_script.sh")
NON_MIX_DIRS = {"results"}

NODELIST = (
    "dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],"
    "dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24,34],"
    "dgx-3nb-06-[04,14,34],dgx-3nb-07-[04,14,24,34],"
    "dgx-3nb-08-[04,24,34],dgx-3nb-09-[04,14,24,34],"
    "dgx-3nb-14-[04,24,34],dgx-3nb-15-[04,14,24,34],"
    "dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],"
    "dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],"
    "dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],"
    "dgx-3nc-04-[24,34],dgx-3nd-02-04"
)


def main() -> None:
    sources = {name: (SCRIPT_DIR / name).read_text() for name in TEMPLATES}
    mixes = sorted(
        p.name
        for p in ABLATIONS_ROOT.iterdir()
        if p.is_dir() and p.name not in NON_MIX_DIRS
    )
    for mix in mixes:
        substitutions = {"__MIX_NAME__": mix, "__NODELIST__": NODELIST}
        out_dir = SCRIPT_DIR / mix
        out_dir.mkdir(exist_ok=True)
        for name, text in sources.items():
            for key, val in substitutions.items():
                text = text.replace(key, val)
            target = out_dir / name
            target.write_text(text)
            if name.endswith(".sh"):
                target.chmod(0o755)
        print(f"rendered {out_dir.relative_to(SCRIPT_DIR)}")


if __name__ == "__main__":
    main()
