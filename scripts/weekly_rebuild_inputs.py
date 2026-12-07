"""Season gate and archive integrity checks for the weekly MLB research workflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from datetime import date, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
from zoneinfo import ZoneInfo

ARCHIVE_REQUIRED = frozenset({"games.parquet", "result_facts.parquet", "outcomes.parquet"})
ARCHIVE_ALLOWED = ARCHIVE_REQUIRED | {"quotes.parquet"}
MAX_ZIP_BYTES = 1024**3
MAX_UNPACKED_BYTES = 4 * 1024**3


def season_window(payload: dict, year: int) -> tuple[date, date]:
    """Read the regular-season opener and last postseason day from MLB."""
    matches = [row for row in payload["seasons"] if str(row["seasonId"]) == str(year)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one MLB season record for {year}")
    season = matches[0]
    start = date.fromisoformat(season["regularSeasonStartDate"])
    regular_end = date.fromisoformat(season["regularSeasonEndDate"])
    end = date.fromisoformat(season.get("postSeasonEndDate") or season["seasonEndDate"])
    if not (start.year == regular_end.year == end.year == year and start <= regular_end <= end):
        raise ValueError(f"Invalid MLB season bounds for {year}")
    return start, end


def fetch_season_window(year: int) -> tuple[date, date]:
    url = f"https://statsapi.mlb.com/api/v1/seasons/{year}?sportId=1"
    with urlopen(url, timeout=20) as response:
        return season_window(json.load(response), year)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_archive(bundle: Path, destination: Path, expected_sha256: str) -> None:
    """Validate a pinned ZIP, then stage only recognized parquet files."""
    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected_sha256):
        raise ValueError("Archive SHA-256 must be exactly 64 hexadecimal characters")
    if bundle.stat().st_size > MAX_ZIP_BYTES:
        raise ValueError("Archive ZIP exceeds the maximum permitted size")
    if sha256_file(bundle) != expected_sha256.lower():
        raise ValueError("Point-in-time archive SHA-256 mismatch")
    if destination.exists():
        raise ValueError("Archive destination already exists; refusing to overwrite")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle) as archive:
        members = archive.infolist()
        names = {member.filename for member in members}
        if len(names) != len(members) or not ARCHIVE_REQUIRED <= names <= ARCHIVE_ALLOWED:
            raise ValueError(
                "Archive must contain only the required parquet files and optional quotes"
            )
        if sum(member.file_size for member in members) > MAX_UNPACKED_BYTES:
            raise ValueError("Archive exceeds the maximum permitted unpacked size")
        with tempfile.TemporaryDirectory(dir=destination.parent) as working_directory:
            staged = Path(working_directory) / "point_in_time"
            staged.mkdir()
            for member in members:
                # Never extract archive paths or apply archive permissions.
                with archive.open(member) as source, (staged / member.filename).open("xb") as out:
                    shutil.copyfileobj(source, out)
            staged.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    season = subparsers.add_parser("season")
    season.add_argument("--date", type=date.fromisoformat)
    season.add_argument("--github-output", type=Path)
    restore = subparsers.add_parser("restore")
    restore.add_argument("bundle", type=Path)
    restore.add_argument("destination", type=Path)
    restore.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        if args.command == "restore":
            restore_archive(args.bundle, args.destination, args.sha256)
            return
        today = args.date or datetime.now(ZoneInfo("America/New_York")).date()
        start, end = fetch_season_window(today.year)
        active = start <= today <= end
        print(f"MLB {today}: {'in season' if active else 'offseason'} ({start} to {end})")
        if args.github_output:
            with args.github_output.open("a", encoding="utf-8") as output:
                output.write(f"in_season={str(active).lower()}\n")
    except (OSError, URLError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        parser.exit(2, f"Weekly rebuild input check failed: {error}\n")


if __name__ == "__main__":
    main()
