"""Train the remaining eight frozen decoders and remeasure all twelve meshes."""
import argparse
from unittest.mock import patch

import decoder_check as frozen
from decoder_check import base, decoder
from m2_seeds import MESHES

FIRST = (*base.MESHES, *frozen.MESHES)
NEW = tuple(m for m in MESHES if m not in FIRST)
REPORT = decoder.REPORT / "full"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    frozen.check()
    assert len(set(MESHES)) == 12 and len(NEW) == 8
    for mesh in MESHES:
        base.paths(mesh)
    if not args.evaluate_only:
        with patch.object(base, "MESHES", NEW):
            decoder.run()
    frozen.check()
    import efficient_pe_eval
    efficient_pe_eval.main(decoder=True, check_meshes=MESHES, report_dir=REPORT)
    from decoder_summary import summarize
    summarize(REPORT, NEW)


if __name__ == "__main__":
    main()
