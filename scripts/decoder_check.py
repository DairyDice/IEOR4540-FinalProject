"""Apply the frozen Tube/Vessel decoder to two additional meshes."""
from unittest.mock import patch

import efficient_decoder as decoder
from efficient_decoder import base

MESHES = ("thingi-34785", "shapenet-bench")
FROZEN = "fac7469b1d4b8847229a736b2d898804da494f75ed2ee25a1adfa527412b6d90"
CORE = "178e3f5f6efd500e70d4c9a5fa85ea5d540e123e52d1f98d81ac632337c2a365"


def check():
    expected = dict(data="study", steps=10000, batch=256, lr=.001, resolution=65,
                    interval=250, holdout_seed=120315, features=256, chamfer_seed=4540,
                    decoder_sha256=FROZEN)
    assert decoder.settings() == expected and base.trainer.code_version() == CORE
    assert base.SEED == 4540 and base.CFG["profile"] == "v2_phase2"
    assert not set(MESHES).intersection(base.MESHES)
    for mesh in MESHES:
        base.paths(mesh)


if __name__ == "__main__":
    check()
    with patch.object(base, "MESHES", MESHES):
        decoder.run()
    check()
    import efficient_pe_eval
    efficient_pe_eval.main(decoder=True, check_meshes=MESHES)
