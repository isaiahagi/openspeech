"""Extract a small LJSpeech subset from a bounded byte range of the official archive."""

import argparse
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import soundfile as sf

URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
MIB = 1024**2
MEMBER = re.compile(r"LJSpeech-1\.1/wavs/(LJ[0-9]+-[0-9]+)\.wav")


def fetch(output: Path, count: int, max_mib: int = 32) -> None:
    if not 1 <= max_mib <= 384 or not 1 <= count <= 1300:
        raise ValueError("Use at most 384 MiB and 1,300 clips for a bounded extraction")
    prefix_bytes = max_mib * MIB
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    request = Request(URL, headers={"Range": f"bytes=0-{prefix_bytes - 1}"})
    with TemporaryDirectory(dir=output.parent) as temporary, urlopen(request, timeout=60) as response:
        length = int(response.headers.get("Content-Length", "0"))
        if (response.status != 206 or not 0 < length <= prefix_bytes
                or not response.headers.get("Content-Range", "").startswith(f"bytes 0-{length - 1}/")):
            raise ValueError("Server did not honor the bounded range; no full-corpus download attempted")
        subset = Path(temporary) / "subset"
        (subset / "wavs").mkdir(parents=True)
        metadata = {}
        lines = []
        ids = set()
        with tarfile.open(fileobj=response, mode="r|bz2") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                if member.name == "LJSpeech-1.1/metadata.csv":
                    with archive.extractfile(member) as source:
                        for row in source.read().decode("utf-8-sig").splitlines():
                            if row.strip():
                                metadata[row.split("|", 1)[0]] = row
                    continue
                match = MEMBER.fullmatch(member.name)
                if not match or match[1] not in metadata or match[1] in ids:
                    continue
                key = match[1]
                path = subset / "wavs" / f"{key}.wav"
                with archive.extractfile(member) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                info = sf.info(path)
                _, raw, normalized = metadata[key].split("|", maxsplit=2)
                if (info.samplerate != 22050 or info.channels != 1 or info.subtype != "PCM_16"
                        or info.frames < 1 or not raw.strip() or not normalized.strip()):
                    raise ValueError(f"Unexpected waveform or transcript in the official archive: {key}")
                lines.append(metadata[key])
                ids.add(key)
                if len(lines) == count:
                    break
        if len(lines) != count:
            raise ValueError(f"Only {len(lines)} matched clips found; no subset was published")
        (subset / "metadata.csv").write_text("\n".join(sorted(lines)) + "\n", encoding="utf-8")
        subset.rename(output)
    print(f"Prepared {len(lines)} official 22,050 Hz mono PCM16 clips in {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("datasets/ljspeech-50"))
    parser.add_argument("--count", type=int, default=50, metavar="1..1300")
    parser.add_argument("--max-mib", type=int, default=32, metavar="1..384")
    args = parser.parse_args()
    try:
        fetch(args.output, args.count, args.max_mib)
    except FileExistsError:
        parser.error(f"Output already exists: {args.output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
