import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from benchmarks.common import sha256_file

BASE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
ARTIFACTS = {
    "generator_v2": ("1gfouaWecMbmfqIdWYs-KtsULIdYCveYW",
                     "3fac378c5918fb2c102733f21eeaa8e9a4ca6cda24dbfddc55bbb947c78d562f"),
    "config_v2.json": ("1vxXvAdsCtAk8jbYBxAd7KANeqNPVtsTW",
                       "fb61019b59922086dc4149ede63332ab21a5deb0aa5b51edc79f9995fc4c9736"),
}


def fetch(path: Path, file_id: str, digest: str) -> None:
    if path.is_file():
        if sha256_file(path) == digest:
            return
        raise ValueError(f"Existing file has the wrong SHA-256; move it before retrying: {path}")
    with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as stream:
        temp = Path(stream.name)
    try:
        with urlopen(BASE + file_id, timeout=30) as response, temp.open("wb") as stream:
            copyfileobj(response, stream)
        if sha256_file(temp) != digest:
            raise ValueError(f"Download failed SHA-256 verification: {path.name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and verify upstream LJSpeech HiFi-GAN V2 for local research.")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/hifigan"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (file_id, digest) in ARTIFACTS.items():
        path = args.output / name
        fetch(path, file_id, digest)
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
