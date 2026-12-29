from pathlib import Path
import random
import shutil
import urllib.request
import zipfile
import cv2
import numpy as np

URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
data = Path("data")
root = data/"Kvasir-SEG"


def prepare():
    if not root.exists():
        archive = data/"raw/kvasir-seg.zip"
        archive.parent.mkdir(exist_ok=True, parents=True)
        if not archive.exists():
            tmp = archive.with_suffix(".partial")
            urllib.request.urlretrieve(URL, tmp)
            tmp.replace(archive)
        stage = data/"extracting"
        stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                p = Path(member)
                if p.parent.as_posix() in ("Kvasir-SEG/images", "Kvasir-SEG/masks") and p.suffix == ".jpg":
                    dst = stage/p.parent.name/p.name
                    dst.parent.mkdir(exist_ok=True)
                    with z.open(member) as src, dst.open("xb") as out:
                        shutil.copyfileobj(src, out)
        stage.rename(root)
    images, masks = [{p.name for p in (root/sub).glob("*.jpg")} for sub in ("images", "masks")]
    if images != masks or len(images) != 1000:
        raise ValueError((len(images), len(masks), images ^ masks))
    names = sorted(images)
    for name in names:
        x, y = [cv2.imdecode(np.fromfile(root/sub/name, np.uint8), flag)
                for sub, flag in (("images", 1), ("masks", 0))]
        if x is None or y is None or x.shape[:2] != y.shape or not (y > 127).any():
            raise ValueError(name)
    random.Random(42).shuffle(names)
    (data/"splits").mkdir(exist_ok=True)
    for split, rows in zip(("train", "val", "test"), (names[:800], names[800:900], names[900:])):
        path = data/"splits"/(split+".txt")
        if path.exists() and path.read_text().splitlines() != rows:
            raise ValueError(f"Conflicting split {path}")
        path.write_text(chr(10).join(rows)+chr(10))
        print(split, len(rows))
    print("DATA_OK 1000")


if __name__ == "__main__":
    prepare()
