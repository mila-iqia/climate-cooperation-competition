"""Download Eora2 source archives without exposing the access token in output.

The Eora2 service expects the user's token as a query parameter. This script reads it
locally from ``.env`` or ``EORA_TOKEN``; it never includes request URLs in diagnostics.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[2]
LATEST_URL = "https://www.eora.org/r2/Eoras/latest.json"
STRUCTURE_URL = "https://www.eora.org/Eora2Structure.xlsx"
MIN_YEAR = 1990
MAX_YEAR = 2015



class DownloadError(RuntimeError):
    """A sanitized download or archive error."""


def _dotenv_value(name: str) -> str | None:
    value = os.environ.get("EORA_TOKEN") if name == "token" else None
    if value:
        return value
    dotenv = ROOT / ".env"
    if not dotenv.is_file():
        return None
    for line in dotenv.read_text().splitlines():
        key, separator, raw = line.partition("=")
        if separator and key.strip() == name:
            return raw.strip().strip("\"'")
    return None


def _get_bytes(url: str, label: str) -> bytes:
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; Eora2DataDownloader/1.0)"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise DownloadError(f"{label} request failed with HTTP {error.code}") from None
    except (OSError, urllib.error.URLError, TimeoutError):
        raise DownloadError(f"{label} request failed") from None


def _safe_extract(archive_path: Path, destination: Path) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    extracted = []
    root = destination.resolve()
    try:
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                try:
                    target.relative_to(root)
                except ValueError:
                    raise DownloadError(
                        f"Unsafe path in {archive_path.name}: {member.filename!r}"
                    ) from None
                archive.extract(member, destination)
                extracted.append(member.filename)
    except zipfile.BadZipFile:
        raise DownloadError(f"{archive_path.name} is not a valid ZIP archive") from None
    return extracted


def _expected_raw_files(
    year_root: Path, model: str, year: int
) -> dict[str, tuple[Path, ...]]:
    raw = year_root / "raw"
    return {
        "indices": tuple(
            raw / "indices" / f"labels_{name}.txt"
            for name in ("Q", "T", "v", "y")
        ),
        "T": (raw / f"Eora2_{model}_T_{year}_basic_price.txt",),
        "y": (raw / f"Eora2_{model}_y_{year}_basic_price.txt",),
        "QT": (raw / f"Eora2_{model}_QT_{year}.txt",),
        "Qy": (raw / f"Eora2_{model}_Qy_{year}.txt",),
        "x": (
            raw / f"Eora2_{model}_x_{year}_basic_price.txt",
            raw / f"Eora2_{model}_x_{year}.txt",
        ),
    }


def _has_complete_raw_data(year_root: Path, model: str, year: int) -> bool:
    expected = _expected_raw_files(year_root, model, year)
    return (
        all(
            all(path.is_file() for path in files)
            for name, files in expected.items()
            if name != "x"
        )
        and any(path.is_file() for path in expected["x"])
    )


def _find_cached_version(out_dir: Path, model: str, year: int) -> str | None:
    if not out_dir.is_dir():
        return None
    versions = sorted(out_dir.iterdir(), key=lambda path: path.name, reverse=True)
    for version_dir in versions:
        year_root = version_dir / model / str(year)
        if (
            version_dir.is_dir()
            and _has_complete_raw_data(year_root, model, year)
        ):
            return version_dir.name
    for version_dir in versions:
        year_root = version_dir / model / str(year)
        has_local_files = any(path.is_file() for path in year_root.rglob("*"))
        if version_dir.is_dir() and has_local_files:
            return version_dir.name
    return None


def _download_archive(
    url: str,
    label: str,
    path: Path,
    *,
    skip_existing: bool,
    required_files: tuple[Path, ...],
) -> None:
    if skip_existing and all(file.is_file() for file in required_files):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if not (skip_existing and path.is_file()):
        path.write_bytes(_get_bytes(url, label))
    _safe_extract(path, path.parent / "raw")
    path.with_suffix(path.suffix + ".extracted").touch()


def download(year: int, model: str, version: str | None, out_dir: Path, skip_existing: bool):
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise DownloadError(f"year must be between {MIN_YEAR} and {MAX_YEAR}")
    if version is None and skip_existing:
        version = _find_cached_version(out_dir, model, year)
    if version is None:
        metadata = json.loads(_get_bytes(LATEST_URL, "Eora2 version metadata"))
        version = metadata["version"]

    version_root = out_dir / version
    year_root = version_root / model / str(year)
    if skip_existing and _has_complete_raw_data(year_root, model, year):
        print(f"Using existing Eora2 {model} {year} data from version {version}")
        print(f"Local source files: {year_root / 'raw'}")
        return

    token = _dotenv_value("token")
    if not token:
        raise DownloadError(
            "Eora2 token missing; set EORA_TOKEN or add token=... to the local .env"
        )

    base = f"https://www.eora.org/r2/Eoras/versions/{version}/datasets/{model}_eora/{year}"
    authenticated = f"?{urlencode({'et': token})}"
    expected_raw_files = _expected_raw_files(year_root, model, year)
    archives = {
        "indices": f"{base}/indices.zip{authenticated}",
        "T": f"{base}/matrices/Eora2_{model}_T_{year}_basic_price.txt.zip{authenticated}",
        "y": f"{base}/matrices/Eora2_{model}_y_{year}_basic_price.txt.zip{authenticated}",
        "QT": f"{base}/matrices/Eora2_{model}_QT_{year}.txt.zip{authenticated}",
        "Qy": f"{base}/matrices/Eora2_{model}_Qy_{year}.txt.zip{authenticated}",
    }

    for name, url in archives.items():
        _download_archive(
            url,
            name,
            year_root / f"{name}.zip",
            skip_existing=skip_existing,
            required_files=expected_raw_files[name],
        )

    x_path = year_root / "x.zip"
    x_files = expected_raw_files["x"]
    if not (skip_existing and any(path.is_file() for path in x_files)):
        urls = (
            f"{base}/matrices/Eora2_{model}_x_{year}_basic_price.txt.zip{authenticated}",
            f"{base}/matrices/Eora2_{model}_x_{year}.txt.zip{authenticated}",
        )
        failure = None
        for index, url in enumerate(urls):
            try:
                _download_archive(
                    url,
                    "x",
                    x_path,
                    skip_existing=skip_existing,
                    required_files=(x_files[index],),
                )
                failure = None
                break
            except DownloadError as error:
                failure = error
                if "HTTP 404" not in str(error):
                    raise
        if failure is not None:
            raise failure

    version_root.mkdir(parents=True, exist_ok=True)
    public_files = {
        "Eora2Structure.xlsx": STRUCTURE_URL,
        "satellite_categories.json": (
            f"https://www.eora.org/r2/Eoras/versions/{version}/common/satellite_categories.json"
        ),
    }
    for name, url in public_files.items():
        destination = version_root / name
        if not (skip_existing and destination.is_file()):
            destination.write_bytes(_get_bytes(url, name))

    print(f"Downloaded Eora2 version {version}, model {model}, year {year}")
    print(f"Source archives and extracted files: {year_root}")
    for archive in sorted(year_root.glob("*.zip")):
        try:
            with zipfile.ZipFile(archive) as source:
                print(f"  {archive.name}: {', '.join(source.namelist())}")
        except zipfile.BadZipFile:
            raise DownloadError(f"{archive.name} is not a valid ZIP archive") from None


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    year_group = parser.add_mutually_exclusive_group()
    year_group.add_argument(
        "--year",
        type=int,
        default=MAX_YEAR,
        help=f"Year to download ({MIN_YEAR}-{MAX_YEAR} only)",
    )
    year_group.add_argument(
        "--all-years",
        action="store_true",
        help=f"Download every licensed year ({MIN_YEAR}-{MAX_YEAR}); this may require substantial storage",
    )
    parser.add_argument("--model", choices=("common", "full"), default="common")
    parser.add_argument("--version")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "csv_asset/mrio/eora2")
    parser.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=True
    )
    args = parser.parse_args()
    try:
        years = range(MIN_YEAR, MAX_YEAR + 1) if args.all_years else (args.year,)
        for year in years:
            download(year, args.model, args.version, args.out_dir, args.skip_existing)
    except DownloadError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
