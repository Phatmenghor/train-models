"""Pre-download catalog weights with curl (resumable), for slow or unreliable links.

Files land where the registry expects them; `shadow models download <id>` then verifies the
checksums and registers them without downloading again.
Usage: python scripts/fetch_weights.py <model-id> [<model-id> ...]
"""
import fnmatch
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def files_of(entry: dict):
    if entry["source"] == "url":
        yield from ((item["name"], item["url"]) for item in entry["files"])
        return
    base = f"https://huggingface.co/{entry['repo']}"
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{entry['repo']}/revision/{entry['revision']}",
                                timeout=60) as response:
        names = [s["rfilename"] for s in json.load(response)["siblings"]]
    for name in names:
        if not entry.get("files") or any(fnmatch.fnmatch(name, pattern) for pattern in entry["files"]):
            yield name, f"{base}/resolve/{entry['revision']}/{name}"


def main() -> int:
    catalog = yaml.safe_load((ROOT / "config" / "models.yaml").read_text(encoding="utf-8"))["models"]
    failed = []
    for model_id in sys.argv[1:]:
        entry = catalog[model_id]
        folder = ROOT / "data" / "models" / model_id / entry["revision"][:12]
        for name, url in files_of(entry):
            target = folder / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            print(f"{model_id}: {name}", flush=True)
            code = subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "20", "--retry-delay", "5",
                                   "--retry-all-errors", "-o", str(partial), url]).returncode
            if code:
                failed.append(f"{model_id}/{name} (curl {code})")
            else:
                partial.replace(target)
        print(f"done {model_id}", flush=True)
    print("failed:", failed)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
