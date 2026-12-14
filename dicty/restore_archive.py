"""Join and verify the Dicty 26110 release assets."""

import argparse
import hashlib
import json
from pathlib import Path


def restore(downloads):
    manifest = json.loads(Path(__file__).with_name("release-archive.json").read_text())
    output = downloads / manifest["archive"]
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_suffix(".zip.tmp")
    whole_hash = hashlib.sha256()
    size = 0
    with temporary.open("xb") as destination:
        try:
            for part in manifest["parts"]:
                path = downloads / part["name"]
                if path.stat().st_size != part["bytes"]:
                    raise ValueError(f"Unexpected size: {path}")
                part_hash = hashlib.sha256()
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(8 * 1024**2), b""):
                        destination.write(chunk)
                        whole_hash.update(chunk)
                        part_hash.update(chunk)
                        size += len(chunk)
                if part_hash.hexdigest() != part["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {path}")
            if size != manifest["bytes"] or whole_hash.hexdigest() != manifest["sha256"]:
                raise ValueError("The combined ZIP does not match the original archive")
        except BaseException:
            destination.close()
            temporary.unlink()
            raise
    temporary.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("downloads", type=Path)
    print(restore(parser.parse_args().downloads))
