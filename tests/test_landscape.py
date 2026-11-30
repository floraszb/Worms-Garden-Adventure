import unittest
import numpy as np

from graphics.landscape import (
    generate_landscape_layout,
    _CONE,
    _CYLINDER,
    _FIR_CROWN,
)


class TestFairytaleLandscape(unittest.TestCase):
    def test_layout_is_deterministic(self):
        self.assertEqual(
            generate_landscape_layout(23, 15),
            generate_landscape_layout(23, 15),
        )

    def test_all_decorations_are_outside_the_maze(self):
        for prop in generate_landscape_layout(23, 15):
            x, _, z = prop["position"]
            self.assertTrue(x < 0 or x > 23 or z < 0 or z > 15)

    def test_layout_contains_multiple_fairytale_prop_types(self):
        kinds = {prop["kind"] for prop in generate_landscape_layout(23, 15)}
        self.assertEqual(kinds, {"tree", "bush", "flower", "mushroom", "crystal", "rock"})

    def test_landscape_meshes_have_valid_outward_normals(self):
        for mesh in (_CONE, _CYLINDER, _FIR_CROWN):
            self.assertTrue(np.all(np.isfinite(mesh.face_normals)))
            np.testing.assert_allclose(
                np.linalg.norm(mesh.face_normals, axis=1),
                np.ones(len(mesh.face_normals)),
                atol=1e-7,
            )

    def test_cone_base_faces_point_down(self):
        base_normals = _CONE.face_normals[1::2]
        self.assertTrue(np.all(base_normals[:, 1] < -0.99))


if __name__ == "__main__":
    unittest.main()
