"""Download the original upstream research releases from Figshare."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
RELEASES = {
    "geocogent": (28078871, 4, "Single_Agent"),
    "geoagent": (29145008, 1, "Multi_Agent"),
}
USER_AGENT = "GCPCodeGEN supplementary experiment setup"


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def download_file(record, directory):
    name = record["name"]
    if Path(name).name != name:
        raise ValueError(f"Unexpected upstream file name: {name}")
    target = directory / name
    if target.is_file():
        print(f"Already present: {target.name}")
        return target
    data = fetch(record["download_url"])
    expected = record.get("computed_md5")
    if expected and hashlib.md5(data).hexdigest() != expected:
        raise ValueError(f"Download checksum mismatch: {name}")
    target.write_bytes(data)
    print(f"Downloaded: {name}")
    return target


def prepare(method, root=ROOT):
    article_id, version, agent = RELEASES[method]
    directory = Path(root) / agent / "upstream"
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "figshare.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf8"))
    else:
        url = f"https://api.figshare.com/v2/articles/{article_id}/versions/{version}"
        metadata = json.loads(fetch(url))
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                 encoding="utf8")
    files = {record["name"]: record for record in metadata["files"]}
    if method == "geocogent":
        archive = download_file(files["Code.zip"], directory)
        # Only these two extracted Python files are required by the adapter.
        with zipfile.ZipFile(archive) as source:
            for name in ("Code/app.py", "Code/memory.py"):
                target = directory / name
                target.parent.mkdir(parents=True, exist_ok=True)
                content = source.read(name)
                if target.is_file():
                    if target.read_bytes() != content:
                        raise ValueError(f"Local upstream file differs from Code.zip: {name}")
                else:
                    target.write_bytes(content)
        print("GeoCogent adapter dependencies available.")
    else:
        # The original GeoAgent implementation is optional reference material.
        # Its large data archive is not used by the OGE comparison.
        for name, record in files.items():
            if name != "datasets.zip":
                download_file(record, directory)
        print("GeoAgent reference source available.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("geocogent", "geoagent", "both"),
                        default="geocogent")
    args = parser.parse_args()
    methods = tuple(RELEASES) if args.method == "both" else (args.method,)
    for method in methods:
        prepare(method)


if __name__ == "__main__":
    main()
