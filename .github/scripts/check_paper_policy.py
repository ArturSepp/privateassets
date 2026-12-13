"""Check indexed paper publication boundaries, or preview the working tree."""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import zipfile


PRIVATE_ROOTS = {"agents", "data", "papers", "projects"}

PROBES = (
    "papers/",
    "papers/AGENTS.md",
    "papers/README.md",
    "papers/__init__.py",
    "papers/unapproved_paper/replication/reproduce.py",
    "papers/jfqa_matf_pme/drafts/v1/paper.tex",
    "papers/jfqa_matf_pme/private/referee.txt",
    "papers/jfqa_matf_pme/agents/ROADMAP.md",
    "papers/jfqa_matf_pme/paper/unapproved_probe.tex",
    "papers/jfqa_matf_pme/paper/unapproved_probe.pdf",
    "papers/jfqa_matf_pme/presentations/event/slides.pdf",
    "papers/jfqa_matf_pme/replication/data/local/input.csv",
    "papers/jfqa_matf_pme/replication/outputs/run.csv",
    "agents/ROADMAP.md",
    "data/vendor.txt",
    "projects/engagement/record.txt",
)
PROBES += tuple(p.replace("jfqa_matf_pme", "faj_application") for p in PROBES if "jfqa_matf_pme" in p)
PROBES += tuple(
    f"papers/{paper}/{name}"
    for paper in ("jfqa_matf_pme", "faj_application", "matf_alpha", "unapproved_paper")
    for name in ("README.md", ".gitignore", "replication/reproduce.py", "replication/tests/test_example.py")
)


def git(root: Path, *args: str, data: bytes | None = None) -> bytes:
    """Run read-only Git queries without relying on personal exclusions."""
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-c", "core.excludesFile=",
         "-C", str(root), *args], input=data, capture_output=True, check=False,
    )
    if result.returncode not in (0, 1) or (result.returncode and args[0] != "check-ignore"):
        raise RuntimeError(result.stderr.decode("utf-8", errors="replace"))
    return result.stdout


def selected_files(root: Path, worktree: bool) -> list[str]:
    """Select indexed paths, or tracked and visible new working-tree files."""
    names = set(git(root, "ls-files", "-z").decode("utf-8").split("\0")) - {""}
    if worktree:
        names.update(git(root, "ls-files", "--others", "--exclude-standard", "-z")
                     .decode("utf-8").split("\0"))
        names = {name for name in names if name and (root / name).is_file()}
    return sorted(names)


def protected(name: str) -> bool:
    """Reject private trees even when files were force-added."""
    return PurePosixPath(name).parts[0].casefold() in PRIVATE_ROOTS


def check_repository(root: Path, worktree: bool = False) -> list[str]:
    """Evaluate paths against an isolated copy of the selected ignore policy."""
    names = selected_files(root, worktree)
    errors = [f"protected material is tracked: {name}" for name in names if protected(name)]
    with tempfile.TemporaryDirectory(prefix="pa-paper-policy-") as directory:
        fixture = Path(directory)
        git(fixture, "init", "-q")
        # The root policy must protect private trees even in a fresh checkout.
        if ".gitignore" in names:
            contents = (root / ".gitignore").read_bytes() if worktree else git(root, "show", ":.gitignore")
            (fixture / ".gitignore").write_bytes(contents)
        data = ("\0".join(PROBES) + "\0").encode("utf-8")
        ignored = set(git(fixture, "check-ignore", "--no-index", "-z", "--stdin", data=data)
                      .decode("utf-8").split("\0")) - {""}
        errors.extend(f"missing default ignore protection: {name}"
                      for name in PROBES if name not in ignored)
    return errors


def check_artifacts(directory: Path) -> list[str]:
    """Reject paper or agent workspaces in both wheel and source archives."""
    wheels = sorted(directory.glob("*.whl"))
    sources = sorted(directory.glob("*.tar.gz"))
    errors = []
    if not wheels or not sources:
        errors.append("artifact check requires both a wheel and a .tar.gz source distribution")
    for path in wheels + sources:
        if path.suffix == ".whl":
            with zipfile.ZipFile(path) as archive:
                names = archive.namelist()
        else:
            with tarfile.open(path) as archive:
                names = archive.getnames()
        for name in names:
            if {part.casefold() for part in PurePosixPath(name).parts} & (PRIVATE_ROOTS | {"outputs"}):
                errors.append(f"research workspace shipped in {path.name}: {name}")
    return errors


def main() -> int:
    """Run the index, worktree-preview or archive check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktree", action="store_true", help="preview unstaged changes")
    parser.add_argument("--artifacts", type=Path, help="check wheels and source archives")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    errors = (check_artifacts(args.artifacts) if args.artifacts
              else check_repository(root, args.worktree))
    if errors:
        print("Paper policy failed:\n- " + "\n- ".join(errors))
        return 1
    mode = "archives" if args.artifacts else "working tree" if args.worktree else "Git index"
    print(f"PASS: paper publication policy ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
