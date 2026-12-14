import importlib.util
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import trimesh

from sdf.data import labels, load_mesh, sample_surface
from scripts.shapenet_subset import choose


class Geometry(unittest.TestCase):
    def test_sphere_distance(self):
        mesh,_=load_mesh("sphere")
        rng=np.random.default_rng(23)
        x=np.vstack([np.zeros((1,3)),[[1.,0.,0.]], rng.uniform(-1,1,(128,3))])
        sdf=labels(mesh,x)
        self.assertLess(sdf[0],0)
        self.assertGreater(sdf[1],0)
        self.assertLess(np.max(np.abs(sdf-(np.linalg.norm(x,axis=1)-.8))),.005)
        p,n=sample_surface(mesh,32,rng)
        self.assertTrue(np.all(labels(mesh,p-.0001*n)<0))
        self.assertTrue(np.all(labels(mesh,p+.0001*n)>0))

    @unittest.skipUnless(importlib.util.find_spec("pymeshlab"), "install requirements-geometry.txt for import screening")
    def test_authorized_zip_selection_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with ZipFile(root/"fixture.zip","w") as z:
                z.writestr("synset/a/models/model_normalized.obj","v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
                z.writestr("synset/b/models/model_normalized.obj",trimesh.creation.box().export(file_type="obj"))
            with ZipFile(root/"fixture.zip") as z:
                path,log=choose(z,"chair",root,"offline-test",2)
            self.assertTrue(path.exists())
            self.assertIn("excluded",log[0])
            self.assertEqual(log[1]["model_id"],"b")
