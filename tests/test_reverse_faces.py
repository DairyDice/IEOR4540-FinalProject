from pathlib import Path
import tempfile
import unittest
import numpy as np
import trimesh

from scripts.shapenet_fallback import collapse


class ExactReverse(unittest.TestCase):
    def test_preserves_first_winding_and_refuses_other_repairs(self):
        mesh=trimesh.creation.box()
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"raw.obj"
            dst=Path(tmp)/"selected.obj"
            def write(vertices,faces):
                with src.open("w") as f:
                    np.savetxt(f,vertices,fmt="v %.17g %.17g %.17g")
                    np.savetxt(f,faces+1,fmt="f %d %d %d")
            write(mesh.vertices,np.vstack((mesh.faces,mesh.faces[:,::-1])))
            self.assertEqual(collapse(src,dst)["removed_faces"],12)
            np.testing.assert_array_equal(trimesh.load_mesh(dst,process=False).triangles,mesh.triangles)
            write(mesh.vertices,np.vstack((mesh.faces,mesh.faces)))
            with self.assertRaisesRegex(ValueError,"same winding"):
                collapse(src,dst)
            write(np.vstack((mesh.vertices,mesh.vertices+1e-10)),np.vstack((mesh.faces,mesh.faces[:,::-1]+len(mesh.vertices))))
            with self.assertRaisesRegex(ValueError,"No eligible reversal"):
                collapse(src,dst)
