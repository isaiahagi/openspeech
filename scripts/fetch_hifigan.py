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
    "generator_v3": ("18TNnHbr4IlduAWdLrKcZrqmbfPOed1pS",
                     "b5e89fc0c45924525b7bd0c974aaf8b55aa8e0f9115a83356632d5aa11b8a554"),
    "config_v3.json": ("1J1IUOdEa26oz1q_MM5CLD-76qc700EfW",
                       "371df13ad37c047fade63661b5a037c1cd93b4ae4bc9c6d4906a0fbdded3581d"),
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
    parser = argparse.ArgumentParser(description="Fetch verified upstream LJSpeech HiFi-GAN weights for local research.")
    parser.add_argument("--variant", choices=["v2", "v3"], default="v2")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/hifigan"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in (f"generator_{args.variant}", f"config_{args.variant}.json"):
        file_id, digest = ARTIFACTS[name]
        path = args.output / name
        try:
            fetch(path, file_id, digest)
        except (OSError, ValueError) as error:  # URLError is an OSError
            parser.error(f"Could not fetch {name}: {error}")
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
