"""Step 7: build the package the DS team sends to ICT (no git repo needed on their side).

    python handover/build_handover.py            # -> dist/food_calorie_module/ + dist/food_calorie_module_<date>.zip
    python handover/build_handover.py --no-check # skip running the self-check inside the built copy

The package holds only what the app needs at run time (pipeline/test_handover.py: RUNTIME_FILES), the ICT
self-check, a sample photo with its expected result, the ICT README and the evaluation summary.
No training data, no private photos, no datasets whose licence forbids sharing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from test_handover import RUNTIME_FILES  # noqa: E402

NAME = "food_calorie_module"
EXTRA = {  # destination in the package -> source in the repo
    "pipeline/test_handover.py": "pipeline/test_handover.py",
    "sample/sample_meal.png": "handover/sample/sample_meal.png",
    "sample/expected_output.json": "handover/sample/expected_output.json",
    "README.md": "handover/README_ICT.md",
    "requirements.txt": "handover/requirements.txt",
    "docs/TONG_QUAN_DU_AN.md": "docs/guides/tong_quan_du_an_vi.md",
    "docs/ict_output_fields_vi.md": "docs/guides/ict_output_fields_vi.md",
    "docs/evaluation_results.md": "reports/evaluation_results.md",
    "docs/vfn_test_confusion_matrix.png": "reports/step6/vfn_test_confusion_matrix_normalized.png",
}


def manifest(repo: Path) -> list[tuple[str, Path]]:
    """(path in package, file in repo) for every file shipped."""
    items = [(f, repo / f) for f in RUNTIME_FILES]
    items += [(dst, repo / src) for dst, src in EXTRA.items()]
    return items


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build(out_dir: Path) -> Path:
    pkg = out_dir / NAME
    if pkg.exists():
        shutil.rmtree(pkg)  # our own previous build output
    missing = [str(src) for _, src in manifest(REPO) if not src.is_file()]
    if missing:
        raise SystemExit(f"missing files: {missing}")
    for dst, src in manifest(REPO):
        (pkg / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, pkg / dst)
    shipped = [str(src.relative_to(REPO)) for _, src in manifest(REPO)]
    dirty = " (with uncommitted changes)" if _git("status", "--porcelain", "--", *shipped) else ""
    lines = [f"Food calorie module, built {dt.date.today().isoformat()} from git commit {_git('rev-parse', '--short', 'HEAD')}{dirty}",
             "", "SHA-256 of the model and data files:"]
    lines += [f"  {_sha256(pkg / f)}  {f}" for f in RUNTIME_FILES if not f.endswith(".py")]
    (pkg / "VERSION.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return pkg


def check(pkg: Path) -> bool:
    """Run the ICT self-check inside the built copy, from another folder, without the repo on the path."""
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([sys.executable, str(pkg / "pipeline/test_handover.py"), "--quiet", "--out", str(Path(tmp) / "debug.jpg")],
                           cwd=tmp, capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:] if r.returncode else "")
    for cache in pkg.rglob("__pycache__"):
        shutil.rmtree(cache)
    return r.returncode == 0


def zip_package(pkg: Path) -> Path:
    zpath = pkg.parent / f"{NAME}_{dt.date.today().strftime('%Y%m%d')}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(pkg.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(pkg.parent))
    return zpath


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(REPO / "dist"))
    ap.add_argument("--no-check", action="store_true")
    a = ap.parse_args()
    pkg = build(Path(a.out))
    print(f"built {pkg} ({len(manifest(REPO)) + 1} files)")
    if not a.no_check and not check(pkg):
        print("self-check FAILED in the built copy; no zip written")
        return 1
    z = zip_package(pkg)
    print(f"zip: {z} ({z.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
