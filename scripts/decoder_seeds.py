"""Repeat the frozen decoder protocol in a separate process per seed."""
import argparse
from unittest.mock import patch

from decoder_panel import base, decoder, frozen, MESHES
from m2_seeds import SEEDS

ROOT = decoder.ROOT.parent / "decoder_seeds"
REPORT = decoder.REPORT / "seeds"


def run(seed):
    frozen.check()
    assert seed in SEEDS and len(set(MESHES)) == 12
    for mesh in MESHES:
        base.paths(mesh)
    with patch.object(base, "MESHES", MESHES), patch.object(base, "SEED", seed), \
            patch.object(decoder, "ROOT", ROOT):
        decoder.run()
    frozen.check()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=SEEDS)
    run(parser.parse_args().seed)
