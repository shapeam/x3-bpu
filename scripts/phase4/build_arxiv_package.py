#!/usr/bin/env python3
"""Compile paper/main.tex with BibTeX and build a flat arXiv submission tarball.

Generates an updated `paper/main.pdf` and a standalone flat source package
`paper/arxiv_submission.tar.gz` verified in an isolated staging directory
without `refs.bib` (mirroring arXiv AutoTeX compilation behavior).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

FIGURES = [
    "fig1_e2e_breakdown.pdf",
    "fig2_crossover_curves.pdf",
    "fig3_boundary_ablation.pdf",
    "fig4_smoothquant_fidelity.pdf",
    "fig5_cluster_scaling.pdf",
]


def to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    if not drive:
        return resolved.as_posix()
    return f"/mnt/{drive}{resolved.as_posix()[2:]}"


def run_wsl(cmd: str) -> None:
    proc = subprocess.run(
        ["wsl", "-e", "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        raise RuntimeError(f"WSL command failed ({proc.returncode}): {cmd}")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    paper_dir = repo_root / "paper"
    paper_wsl = to_wsl_path(paper_dir)

    print("[1/4] Compiling paper/main.tex + refs.bib via WSL pdflatex/bibtex...")
    compile_cmd = (
        f"cd '{paper_wsl}' && "
        "pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && "
        "bibtex main >/dev/null && "
        "pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && "
        "pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null"
    )
    run_wsl(compile_cmd)

    bbl_path = paper_dir / "main.bbl"
    if not bbl_path.exists():
        raise FileNotFoundError(f"Expected generated {bbl_path}")
    bbl_text = bbl_path.read_text(encoding="utf-8")
    bibitem_count = bbl_text.count("\\bibitem")
    print(f"      Generated main.pdf ({(paper_dir / 'main.pdf').stat().st_size} bytes) and main.bbl ({bibitem_count} bibitems)")

    print("[2/4] Staging flat directory for arXiv AutoTeX simulation...")
    with tempfile.TemporaryDirectory(prefix="arxiv_stage_") as tmp_str:
        stage_dir = Path(tmp_str)

        tex_src = (paper_dir / "main.tex").read_text(encoding="utf-8")
        flat_tex = tex_src.replace("figures/fig", "fig")
        (stage_dir / "main.tex").write_text(flat_tex, encoding="utf-8", newline="\n")
        shutil.copy2(bbl_path, stage_dir / "main.bbl")

        for fig_name in FIGURES:
            src_fig = paper_dir / "figures" / fig_name
            if not src_fig.exists():
                raise FileNotFoundError(f"Missing figure: {src_fig}")
            shutil.copy2(src_fig, stage_dir / fig_name)

        stage_wsl = to_wsl_path(stage_dir)
        print("[3/4] Running standalone 2-pass pdflatex check (no .bib, no bibtex)...")
        verify_cmd = (
            f"cd '{stage_wsl}' && "
            "pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null && "
            "pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null"
        )
        run_wsl(verify_cmd)

        log_text = (stage_dir / "main.log").read_text(encoding="utf-8", errors="replace")
        bad_markers = [
            "LaTeX Warning: Citation",
            "LaTeX Warning: Reference",
            "There were undefined references",
            "Undefined control sequence",
        ]
        found_bad = [m for m in bad_markers if m in log_text]
        if found_bad:
            raise RuntimeError(f"arXiv flat verification warnings/errors: {found_bad}")

        tar_path = paper_dir / "arxiv_submission.tar.gz"
        print(f"[4/4] Packaging flat archive {tar_path.name}...")
        package_files = ["main.tex", "main.bbl", *FIGURES]
        with tarfile.open(tar_path, "w:gz") as tf:
            for fname in package_files:
                tf.add(stage_dir / fname, arcname=fname)

    for ext in (".aux", ".bbl", ".blg", ".log", ".out", ".fdb_latexmk", ".fls"):
        temp_file = paper_dir / f"main{ext}"
        if temp_file.exists():
            temp_file.unlink()

    with tarfile.open(tar_path, "r:gz") as tf:
        members = [(m.name, m.size) for m in tf.getmembers()]
    print(f"VERIFIED_ARXIV_PACKAGE: {tar_path.name} ({tar_path.stat().st_size} bytes), bibitems={bibitem_count}, members={len(members)}")
    for name, size in members:
        print(f"  - {name}: {size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
