"""Check locally generated component ZIPs in a disposable, network-disabled container."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile


def verify(archive):
    with TemporaryDirectory() as tmp, zipfile.ZipFile(archive) as bundle:
        folder = Path(tmp)
        sums = dict(line.split("  ", 1)[::-1] for line in bundle.read("checksums.sha256").decode().splitlines())
        assert set(bundle.namelist()) == set(sums) | {"checksums.sha256"}
        for name, expected in sums.items():
            assert (folder / name).resolve().is_relative_to(folder)
            with bundle.open(name) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
        bundle.extractall(tmp)
        env = dict(os.environ, SHADOW_DATA=str(folder / "data"), PYTHONPATH=str(folder / "adapter"))
        env.pop("SHADOW_DB", None)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "infer"], cwd=folder, env=env, check=True)


def infer():
    from shadow import registry
    from shadow.components import create
    import soundfile as sf
    assert Path(registry.__file__).resolve().is_relative_to(Path.cwd() / "adapter")
    meta = json.loads(Path("metadata.json").read_text())
    registry.register_local(meta["id"], Path("model"), meta["meta"])
    source = Path("/fixtures/speech_16k.wav")
    wave, rate = sf.read(source, frames=16_000*24)
    sf.write("line.wav", wave, rate)
    with create(meta["id"], device="cpu", threads=2) as component:
        kind = meta["component"]
        if kind == "voice":
            component.synthesize("សួស្តី", Path("out.wav"))
            assert sf.info("out.wav").frames
        elif kind == "translate":
            assert component.translate(["你好。"])[0]
        elif kind == "speaker":
            assert component.diarize(Path("line.wav"))
        elif kind == "asr":
            assert component.transcribe(Path("line.wav"))
        elif kind == "audio":
            component.separate(Path("line.wav"), Path("bg.wav"), Path("speech.wav"))
            assert sf.info("bg.wav").frames
        else:
            raise ValueError(kind)
    print(meta["id"], "checksums and isolated inference passed", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["infer"]:
        infer()
    else:
        for archive in sorted(Path("/packages").glob("shadow-*.zip")):
            if not archive.name.startswith("shadow-bundle"):
                verify(archive)
