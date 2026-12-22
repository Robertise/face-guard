"""A fixed 3D face model: where 22 mesh landmarks sit on an average head.

Pose estimation needs to know the real 3D shape of the points it sees. The coordinates below are
the vertices of MediaPipe's *canonical face model* (``canonical_face_model.obj``, Apache-2.0, in
centimetres) for the landmark indices in ``MESH_INDICES``. They were copied from that file once;
nothing is downloaded at run time.

The points were chosen to be stiff (they move little when the expression changes) and to spread
over the whole head: forehead, eye corners, nose bridge and tip, mouth corners, chin, and the
cheek edges, which are what make a turn of the head visible in the picture.

Axes follow the camera convention used by OpenCV so that a head facing the camera needs no
rotation: x to the right of the image, y down, z away from the camera. The source file has y up and
z towards the viewer, so y and z change sign here.
"""

from __future__ import annotations

import numpy as np

# (mesh index, x, y, z) as in the source file, in centimetres.
_CANONICAL = (
    (1, 0.0, -1.1269, 7.4756),  # nose tip
    (4, 0.0, -0.4632, 7.5866),  # nose, below the tip
    (5, 0.0, 0.3657, 7.2429),
    (6, 0.0, 2.4733, 5.7886),  # between the eyes
    (9, 0.0, 4.8860, 5.3853),  # forehead, glabella
    (10, 0.0, 8.2618, 4.4815),  # top of the forehead
    (33, -4.4459, 2.6640, 3.1734),  # outer corner of the person's right eye
    (61, -2.4562, -4.3426, 4.2839),  # mouth corner, person's right
    (93, -7.5422, -1.0493, -2.4313),  # cheek edge
    (127, -7.7431, 2.3650, -2.0052),  # cheek edge, upper
    (133, -1.8564, 2.5852, 3.7579),  # inner corner of the person's right eye
    (152, 0.0, -9.4034, 4.2645),  # chin
    (168, 0.0, 3.2710, 5.2360),  # nose bridge
    (197, 0.0, 1.7284, 6.3168),  # nose bridge, lower
    (199, 0.0, -7.9422, 5.1812),  # chin, upper
    (234, -7.6642, 0.6731, -2.4359),  # cheek edge, middle
    (263, 4.4459, 2.6640, 3.1734),  # outer corner of the person's left eye
    (291, 2.4562, -4.3426, 4.2839),  # mouth corner, person's left
    (323, 7.5422, -1.0493, -2.4313),
    (356, 7.7431, 2.3650, -2.0052),
    (362, 1.8564, 2.5852, 3.7579),  # inner corner of the person's left eye
    (454, 7.6642, 0.6731, -2.4359),
)

MESH_INDICES: tuple[int, ...] = tuple(int(row[0]) for row in _CANONICAL)

# Camera-convention coordinates (x right, y down, z away from the camera), shape (22, 3).
MODEL_POINTS: np.ndarray = np.array([(x, -y, -z) for _, x, y, z in _CANONICAL], dtype=np.float64)
MODEL_POINTS.setflags(write=False)

# Index of the nose tip inside MODEL_POINTS; used to draw the pose arrow.
NOSE_TIP = MESH_INDICES.index(1)
