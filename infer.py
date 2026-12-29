import argparse
from src.utils.visualize import infer


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("checkpoint", "input", "output", "mask-dir"):
        parser.add_argument("--"+arg, required=arg != "mask-dir")
    a = parser.parse_args()
    infer(a.checkpoint, a.input, a.mask_dir, a.output)
