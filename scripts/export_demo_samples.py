from pathlib import Path
import shutil
import cv2
import numpy as np

root = Path("data/Kvasir-SEG")
demo = Path("demo_samples")
scores = {}
for name in Path("data/splits/test.txt").read_text().splitlines():
    image, mask = [cv2.imdecode(np.fromfile(root/sub/name, np.uint8), 0) for sub in ("images", "masks")]
    fg = mask > 127
    ring = (cv2.dilate(fg.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~fg
    contrast = abs(image[fg].mean()-image[ring].mean()) if ring.any() else 255
    scores[name] = (fg.mean(), -fg.mean(), contrast, -(image > 240).mean())
rows = []
for label, i in zip(["small", "large", "low contrast", "glare", "small", "large"], (0, 1, 2, 3, 0, 1)):
    name = min(scores, key=lambda k: scores[k][i])
    rows.append(f"{name},{label},{scores.pop(name)[0]:.6f}")
    for sub in ("images", "masks"):
        (demo/sub).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/sub/name, demo/sub/name)
(demo/"samples.csv").write_text("name,selection,foreground_fraction\n"+"\n".join(rows)+"\n")
print(*rows, sep="\n")
