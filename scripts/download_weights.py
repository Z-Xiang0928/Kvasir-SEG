from pathlib import Path
import hashlib
from urllib.request import urlretrieve

FILE = Path("weights/resnet34-b627a593.pth")
SHA256 = "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"


def prepare():
    FILE.parent.mkdir(exist_ok=True)
    path = FILE if FILE.exists() else FILE.with_suffix(".partial")
    if path != FILE:
        urlretrieve("https://download.pytorch.org/models/" + FILE.name, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Invalid SHA-256: {path}")
    if path != FILE:
        path.replace(FILE)
    print(FILE)


if __name__ == "__main__":
    prepare()
