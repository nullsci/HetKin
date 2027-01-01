"""Check and install an optional, locally supplied HetKin thermochemistry snapshot."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import shutil

DATA = Path(__file__).resolve().parents[1] / "src/hetkin/thermo/data"
HASHES = {
    "janaf_gas_public.sqlite": "5c0de06e9c53855f63ddd803d29818dd15633c201626f6927ff3c84cc9deb4f4",
    "shomate_webbook.json": "2879acdad0ad520d38fc762d238bdd52249b7de8eca78846c99621786e5ecddd",
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise SystemExit(f"Unexpected SHA-256 for {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory of authorized local copies")
    parser.add_argument("--install", action="store_true",
                        help="Copy the verified files to the local source tree")
    args = parser.parse_args()
    for name, digest in HASHES.items():
        verify(args.source / name, digest)
        if args.install and (DATA / name).exists():
            verify(DATA / name, digest)
    if args.install:
        DATA.mkdir(exist_ok=True, parents=True)
        for name, digest in HASHES.items():
            if not (DATA / name).exists():
                with (args.source / name).open("rb") as f, (DATA / name).open("xb") as g:
                    shutil.copyfileobj(f, g)
            verify(DATA / name, digest)
    print("Both optional tables verified.")


if __name__ == "__main__":
    main()
