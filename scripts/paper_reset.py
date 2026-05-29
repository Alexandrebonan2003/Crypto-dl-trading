"""Archive and reset data/paper/ for a clean paper trading session.

Moves the current data/paper/ directory to a timestamped archive under
data/paper_archive/ and creates a fresh empty data/paper/.  No data is ever
permanently deleted.

Usage (interactive — prompts for confirmation):
    uv run python scripts/paper_reset.py

Usage (automated — no prompt):
    PAPER_RESET_CONFIRM=1 uv run python scripts/paper_reset.py

See docs/runbook_paper.md for the recommended workflow after a reset.
"""
from __future__ import annotations

import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from loguru import logger

from src.config.logging import setup_logging
from src.config.paths import PATHS

PAPER_DIR: Path = PATHS.REPO_ROOT / "data" / "paper"
ARCHIVE_ROOT: Path = PATHS.REPO_ROOT / "data" / "paper_archive"


def archive_and_reset(
    paper_dir: Path = PAPER_DIR,
    archive_root: Path = ARCHIVE_ROOT,
    auto_confirm: bool = False,
) -> Path | None:
    """Archive data/paper/ and recreate it empty.

    Args:
        paper_dir: Directory to archive and reset.
        archive_root: Parent directory for archives.
        auto_confirm: Skip interactive prompt when ``True``.

    Returns:
        Path to the archive directory, or ``None`` if nothing was archived
        (directory was already empty or did not exist).

    Raises:
        SystemExit: If the user declines the interactive prompt.
    """
    if not paper_dir.exists() or not any(paper_dir.iterdir()):
        logger.info("{} is already empty — nothing to archive.", paper_dir)
        paper_dir.mkdir(parents=True, exist_ok=True)
        return None

    contents = sorted(paper_dir.iterdir())

    print(f"\nFiles in {paper_dir}:")
    total_bytes = 0
    for p in contents:
        size = p.stat().st_size if p.is_file() else 0
        total_bytes += size
        print(f"  {p.name:<44s}  {size:>10,d} bytes")
    print(f"\n  Total: {total_bytes:,d} bytes in {len(contents)} item(s)")

    ts_tag = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    archive_dest = archive_root / ts_tag

    print(f"\nArchive destination : {archive_dest}")
    print("No data will be permanently deleted.\n")

    if not auto_confirm:
        try:
            answer = input("Proceed with reset? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer != "y":
            print("Aborted — no changes made.")
            raise SystemExit(0)
    else:
        logger.info("PAPER_RESET_CONFIRM=1 — skipping interactive prompt.")

    # Archive
    archive_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(str(paper_dir), str(archive_dest))
    logger.info(
        "Archived {} item(s) from {} → {}",
        len(contents),
        paper_dir,
        archive_dest,
    )

    # Remove original and recreate empty
    shutil.rmtree(str(paper_dir))
    paper_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Created fresh {}", paper_dir)

    print(f"\n✅ Reset complete.")
    print(f"   Archive : {archive_dest}")
    print(f"   Fresh   : {paper_dir}")
    print("\nNext step:")
    print("   uv run python scripts/run_paper_once.py [--start YYYY-MM-DD --end YYYY-MM-DD]")
    print("   # or: uv run python scripts/run_paper_once.py --mock  (smoke test only)\n")

    return archive_dest


def main() -> None:
    setup_logging("INFO")
    auto_confirm = os.environ.get("PAPER_RESET_CONFIRM", "0") == "1"
    archive_and_reset(auto_confirm=auto_confirm)


if __name__ == "__main__":
    main()
