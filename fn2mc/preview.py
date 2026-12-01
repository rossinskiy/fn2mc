"""Interactive 3D player-model viewport and timestamped source overlay."""

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF, QTransform
from PySide6.QtWidgets import QWidget
from scipy.spatial.transform import Rotation

from .bootstrap import BASE
from .capture import LINKS
from .rig import (BODY, TORSO, HEAD, LEFT_ARM, RIGHT_ARM, LEFT_LEG, RIGHT_LEG,
                  BEND_PIVOT, bend_points, matrices, neutral_clip)

# Vanilla wide-arm player. The layer atlas follows the modern 64x64 skin layout.
# Box bounds are relative to their actual model pivot, with Y increasing downward.
PARTS = {
    TORSO: ((-4, 0, -2), (4, 12, 2), (16, 16), (16, 32), "#4b8982", .25),
    HEAD: ((-4, -8, -4), (4, 0, 4), (0, 0), (32, 0), "#c99671", .5),
    LEFT_ARM: ((-1, -2, -2), (3, 10, 2), (32, 48), (48, 48), "#b88165", .25),
    RIGHT_ARM: ((-3, -2, -2), (1, 10, 2), (40, 16), (40, 32), "#b88165", .25),
    LEFT_LEG: ((-2, 0, -2), (2, 12, 2), (16, 48), (0, 48), "#586181", .25),
    RIGHT_LEG: ((-2, 0, -2), (2, 12, 2), (0, 16), (0, 32), "#586181", .25),
}


def box_faces(low, high, uv, split=None, dimensions=None):
    x, y, z = low
    X, Y, Z = high
    w, h, d = np.rint(np.subtract(high, low) if dimensions is None else dimensions).astype(int)
    u, v = uv
    if split is None:
        spans = [(y, Y, 0, h)]
    else:
        breaks = [y, max(y, split - 2), split, min(Y, split + 2), Y]
        rows = [round(h * (breakpoint - y) / (Y-y)) for breakpoint in breaks]
        spans = [(a, b, lo, hi) for a, b, lo, hi in zip(breaks, breaks[1:], rows, rows[1:]) if hi > lo]
    for a, b, lo, hi in spans:
        top, bottom = v + d + lo, v + d + hi
        yield np.array([[x,a,z],[X,a,z],[X,b,z],[x,b,z]]), (u+d, top, w, bottom-top)
        yield np.array([[X,a,Z],[x,a,Z],[x,b,Z],[X,b,Z]]), (u+2*d+w, top, w, bottom-top)
        yield np.array([[x,a,Z],[x,a,z],[x,b,z],[x,b,Z]]), (u, top, d, bottom-top)
        yield np.array([[X,a,z],[X,a,Z],[X,b,Z],[X,b,z]]), (u+d+w, top, d, bottom-top)
    yield np.array([[x,y,Z],[X,y,Z],[X,y,z],[x,y,z]]), (u+d, v, w, d)
    yield np.array([[x,Y,z],[X,Y,z],[X,Y,Z],[x,Y,Z]]), (u+d+w, v, w, d)


def polygon(vertices):
    return QPolygonF([QPointF(float(x), float(y)) for x, y in vertices])


def qimage(rgb):
    return QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()


def flex_mesh(vertices, bone, angle):
    if bone not in BEND_PIVOT or abs(angle) < 1e-8:
        return vertices
    pivot = BEND_PIVOT[bone]
    weight = np.clip((vertices[:, 1] - pivot) / 4 + .5, 0, 1)
    if bone == TORSO:
        weight = 1 - weight
    origin = np.array([0., pivot, 0.])
    transforms = Rotation.from_rotvec(np.c_[weight * angle, weight * 0, weight * 0])
    bent = transforms.apply(vertices - origin) + origin
    # Join the inner faces at their miter. Rotating the centre row along
    # the outer arc on both sides would fold the inner faces over each other.
    side = -1 if bone == TORSO else 1
    depth_sign = side * np.sign(angle)
    inner = (vertices[:, 1] == pivot) & (depth_sign * vertices[:, 2] > 0)
    tangent = np.tan(min(abs(angle), np.pi - 1e-6) / 2)
    depth = np.minimum(depth_sign * vertices[inner, 2], 2 / tangent)
    bent[inner, 1] = pivot - side * tangent * depth
    bent[inner, 2] = depth_sign * depth
    return bent


def texture_transform(projection, quad, width, height, triangle):
    if triangle is None:
        matrix = QTransform()
        source = polygon([[0,0],[width,0],[width,height],[0,height]])
        return matrix if QTransform.quadToQuad(source, quad, matrix) else None
    a, b, c = projection
    if triangle == 0:
        across, down = (b - a) / width, (c - b) / height
    else:
        across, down = (b - c) / width, (c - a) / height
    return QTransform(*across, *down, *a)


class VideoViewport(QWidget):
    seek_subject = Signal(float, float)
    open_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(180, 170)
        self.image = None
        self.points = None
        self.confidence = None
        self.anchor = None
        self.overlay = True
        self.image_rect = QRectF()
        self.setToolTip("Click the subject’s torso to select the person for motion capture.")
        self.setAccessibleName("Source video and pose overlay")

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101114"))
        if self.image is None:
            painter.setPen(QColor("#adb0ba"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Drop a video or click to open")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        width, height = self.image.width() * scale, self.image.height() * scale
        self.image_rect = QRectF((self.width()-width)/2, (self.height()-height)/2, width, height)
        painter.drawImage(self.image_rect, self.image)

        def locate(point):
            return QPointF(self.image_rect.left() + point[0]*width, self.image_rect.top() + point[1]*height)

        if self.overlay and self.points is not None:
            for a, b in LINKS:
                score = min(self.confidence[a], self.confidence[b])
                if score > .1 and np.isfinite(self.points[[a, b]]).all():
                    painter.setPen(QPen(QColor("#79e4a5" if score > .55 else "#ffac80"), 2))
                    painter.drawLine(locate(self.points[a]), locate(self.points[b]))
            for joint, score in zip(self.points, self.confidence):
                if score > .1 and np.isfinite(joint).all():
                    painter.setBrush(QColor("#e4fff1" if score > .55 else "#ffac80"))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawEllipse(locate(joint), 2.5, 2.5)
        if self.anchor is not None:
            painter.setPen(QPen(QColor("#79e4a5"), 2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(locate(self.anchor), 8, 8)

    def mousePressEvent(self, event):
        if self.image is None:
            self.open_requested.emit()
        elif self.image_rect.contains(event.position()):
            x = (event.position().x() - self.image_rect.left()) / self.image_rect.width()
            y = (event.position().y() - self.image_rect.top()) / self.image_rect.height()
            self.seek_subject.emit(x, y)


class PlayerViewport(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(180, 170)
        self.setAccessibleName("Minecraft player preview")
        self.setToolTip("Drag to orbit. Right drag to pan. Scroll to zoom.")
        self.pose = neutral_clip().sample(0)
        self.skin = QImage(str(BASE / "assets" / "default-skin.png"))
        if self.skin.isNull():
            self.skin = None
        self.skeleton = False
        self.axes = False
        self.bending = True
        self.yaw, self.pitch = .40, -.19
        self.distance = 60.
        self.center = np.array([0., 9., 0.])
        self.mouse = None

    def view(self, name):
        self.yaw = {"Front": 0., "Side": np.pi / 2, "Back": np.pi, "Orbit": .40}[name]
        self.pitch = -.19 if name == "Orbit" else 0.
        self.distance = 60.
        self.center = np.array([0., 9., 0.])
        self.update()

    def set_skin(self, path):
        image = QImage(str(path))
        if image.isNull() or image.width() != image.height() or image.width() % 64:
            raise ValueError("Choose a square 64×64 Minecraft PNG skin or an integer upscale.")
        self.skin = image.scaled(64, 64, transformationMode=Qt.TransformationMode.FastTransformation)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#101114"))
        camera = Rotation.from_euler("yx", [self.yaw, self.pitch]).as_matrix()
        optical_axis = camera[:, 2]
        camera_at = self.center - optical_axis * self.distance
        focal = min(self.width(), self.height()) * 1.39
        screen_center = np.array([self.width() / 2, self.height() / 2])

        def project(vertices):
            local = (vertices - camera_at) @ camera
            return local[:, :2] / np.maximum(local[:, 2:3], .1) * focal + screen_center, local[:, 2]

        painter.setPen(QPen(QColor("#252a31"), 1))
        for line in range(-36, 37, 4):
            for coords in ([[line, 24, -36], [line, 24, 36]], [[-36, 24, line], [36, 24, line]]):
                screen, depth = project(np.array(coords))
                if min(depth) > 0:
                    painter.drawLine(*[QPointF(*xy) for xy in screen])

        origins, transforms, bends = matrices(*self.pose)
        if not self.bending:
            bends = np.zeros_like(bends)
        faces = []
        for bone, (low, high, uv, layer, color, grow) in PARTS.items():
            split = BEND_PIVOT.get(bone)
            angle = bends[bone]
            surfaces = [(low, high, uv)]
            if self.skin is not None:
                surfaces.append((np.array(low) - grow, np.array(high) + grow, layer))
            for start, end, atlas in surfaces:
                for verts, texture in box_faces(start, end, atlas, split, np.subtract(high, low)):
                    joint = split is not None and abs(angle) >= 1e-8 and (verts[:, 1] == split).any()
                    verts = flex_mesh(verts, bone, angle) @ transforms[bone].T + origins[bone]
                    # The deformed strips are no longer planar. Projecting
                    # them as quads can drop a whole face from the preview.
                    pieces = enumerate((verts[[0, 1, 2]], verts[[0, 2, 3]])) if joint else [(None, verts)]
                    for triangle, points in pieces:
                        normal = np.cross(points[1] - points[0], points[2] - points[0])
                        if np.dot(normal, camera_at - points.mean(axis=0)) >= 0:
                            continue
                        projection, depth = project(points)
                        if min(depth) <= 0:
                            continue
                        brightness = .72 + .28 * abs(np.dot(normal / max(np.linalg.norm(normal), .001), [0.18, -.48, -.69]))
                        faces.append((float(depth.mean()), projection, texture, color, brightness, triangle))
        for _, projection, texture, color, brightness, triangle in sorted(faces, key=lambda face: face[0], reverse=True):
            quad = polygon(projection)
            if self.skin is None:
                tint = QColor(color).darker(round(100 / brightness))
                painter.setBrush(tint)
                painter.setPen(QPen(tint.darker(110), 1))
                painter.drawPolygon(quad)
            else:
                u, v, w, h = texture
                matrix = texture_transform(projection, quad, w, h, triangle)
                if matrix is not None:
                    painter.save()
                    # A sharply bent, nearly edge-on face can put the
                    # projective texture's horizon inside its source rectangle.
                    clip = QPainterPath()
                    clip.addPolygon(quad)
                    painter.setClipPath(clip)
                    painter.setTransform(matrix)
                    painter.drawImage(QRectF(0, 0, w, h), self.skin, QRectF(u, v, w, h))
                    painter.restore()
        if self.skeleton or self.axes:
            for bone, (low, high, *_other) in PARTS.items():
                path = [[0, 0, 0], [0, BEND_PIVOT.get(bone, high[1]), 0], [0, high[1], 0]]
                if bone == TORSO:
                    path = [[0, low[1], 0], [0, 6, 0], [0, high[1], 0]]
                elif bone == HEAD:
                    path = [[0, 0, 0], [0, -4, 0], [0, -8, 0]]
                points = bend_points(np.array(path), bone, bends[bone]) @ transforms[bone].T + origins[bone]
                if self.skeleton:
                    projected, _ = project(points)
                    painter.setPen(QPen(QColor("#d5ffe5"), 2))
                    painter.drawPolyline(polygon(projected))
                    for x, y in projected:
                        painter.drawEllipse(QPointF(x, y), 2.5, 2.5)
                if self.axes:
                    tips, _ = project(np.vstack([origins[bone], transforms[bone].T*3 + origins[bone]]))
                    for color, tip in zip(("#ff938e", "#77e6a4", "#7fc8ff"), tips[1:]):
                        painter.setPen(QPen(QColor(color), 2))
                        painter.drawLine(QPointF(*tips[0]), QPointF(*tip))

    def mousePressEvent(self, event):
        self.mouse = event.position()

    def mouseMoveEvent(self, event):
        if self.mouse is None:
            return
        delta = event.position() - self.mouse
        self.mouse = event.position()
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.yaw -= delta.x() * .009
            self.pitch = np.clip(self.pitch + delta.y() * .009, -1.48, 1.48)
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            rotation = Rotation.from_euler("yx", [self.yaw, self.pitch])
            self.center -= rotation.apply([delta.x(), delta.y(), 0]) * self.distance / max(1, self.height()) * .68
        self.update()

    def mouseReleaseEvent(self, event):
        self.mouse = None

    def wheelEvent(self, event):
        self.distance = np.clip(self.distance * np.exp(-event.angleDelta().y() / 850), 23, 150)
        self.update()
