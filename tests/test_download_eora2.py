import importlib.util
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

spec = importlib.util.spec_from_file_location(
    "download_eora2",
    Path(__file__).parents[1] / "scripts" / "mrio" / "download_eora2.py",
)
assert spec is not None and spec.loader is not None
download_eora2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_eora2)


MODEL = "common"
YEAR = 2015


def _write_raw_cache(root: Path, *, include_qy: bool = True) -> Path:
    raw = root / "cache-v1" / MODEL / str(YEAR) / "raw"
    files = [
        raw / "indices" / f"labels_{name}.txt"
        for name in ("Q", "T", "v", "y")
    ]
    files.extend(
        raw / f"Eora2_{MODEL}_{block}_{YEAR}{suffix}.txt"
        for block, suffix in (
            ("T", "_basic_price"),
            ("y", "_basic_price"),
            ("QT", ""),
            ("Qy", ""),
            ("x", "_basic_price"),
        )
        if include_qy or block != "Qy"
    )
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return raw


def test_complete_local_cache_needs_no_token_or_network(tmp_path, monkeypatch):
    raw = _write_raw_cache(tmp_path)

    def unexpected(*args, **kwargs):
        raise AssertionError("complete local cache should not access the network")

    monkeypatch.setattr(download_eora2, "_get_bytes", unexpected)
    monkeypatch.setattr(download_eora2, "_dotenv_value", lambda _: None)

    download_eora2.download(YEAR, MODEL, None, tmp_path, skip_existing=True)

    assert (raw / "Eora2_common_Qy_2015.txt").is_file()


def test_partial_local_cache_downloads_only_missing_qy(tmp_path, monkeypatch):
    raw = _write_raw_cache(tmp_path, include_qy=False)
    version_root = raw.parents[2]
    (version_root / "Eora2Structure.xlsx").touch()
    (version_root / "satellite_categories.json").touch()
    requests = []

    payload = BytesIO()
    with ZipFile(payload, "w") as archive:
        archive.writestr("Eora2_common_Qy_2015.txt", "1.0\t2.0\n")

    def fake_get_bytes(url, label):
        requests.append((url, label))
        assert label == "Qy"
        assert "Eora2_common_Qy_2015.txt.zip" in url
        return payload.getvalue()

    monkeypatch.setattr(download_eora2, "_get_bytes", fake_get_bytes)
    monkeypatch.setattr(download_eora2, "_dotenv_value", lambda _: "test-token")

    download_eora2.download(YEAR, MODEL, "cache-v1", tmp_path, skip_existing=True)

    assert [label for _, label in requests] == ["Qy"]
    assert (raw / "Eora2_common_Qy_2015.txt").read_text() == "1.0\t2.0\n"
