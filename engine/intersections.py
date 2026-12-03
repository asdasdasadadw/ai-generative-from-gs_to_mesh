"""VCG/MeshLab triangle self-intersection selection. Reports # intersecting faces."""

import sys
import pymeshlab

mesh = pymeshlab.MeshSet()
mesh.load_new_mesh(sys.argv[1])
mesh.apply_filter("compute_selection_by_self_intersections_per_face")
print(mesh.current_mesh().selected_face_number())
