"""Generate the shallow, closed reflector mesh used by the target satellite."""

import math
from pathlib import Path


RADIUS = 0.25
DEPTH = 0.045
THICKNESS = 0.012
RINGS = 6
SECTORS = 32


def main():
    vertices = [(0.0, 0.0, 0.0)]
    for ring in range(1, RINGS + 1):
        radius = RADIUS * ring / RINGS
        height = DEPTH * (radius / RADIUS) ** 2
        for sector in range(SECTORS):
            angle = 2 * math.pi * sector / SECTORS
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), height))

    back_center = len(vertices) + 1
    vertices.append((0.0, 0.0, -THICKNESS))
    for ring in range(1, RINGS + 1):
        radius = RADIUS * ring / RINGS
        height = DEPTH * (radius / RADIUS) ** 2 - THICKNESS
        for sector in range(SECTORS):
            angle = 2 * math.pi * sector / SECTORS
            vertices.append((radius * math.cos(angle), radius * math.sin(angle), height))

    def vertex_index(back, ring, sector):
        offset = back_center if back else 1
        return offset + (ring - 1) * SECTORS + sector % SECTORS + 1

    faces = []
    for sector in range(SECTORS):
        next_sector = (sector + 1) % SECTORS
        faces.append((1, vertex_index(False, 1, sector), vertex_index(False, 1, next_sector)))
        faces.append(
            (back_center, vertex_index(True, 1, next_sector), vertex_index(True, 1, sector))
        )
        for ring in range(1, RINGS):
            a = vertex_index(False, ring, sector)
            b = vertex_index(False, ring + 1, sector)
            c = vertex_index(False, ring + 1, next_sector)
            d = vertex_index(False, ring, next_sector)
            faces.extend(((a, b, c), (a, c, d)))
            a = vertex_index(True, ring, sector)
            b = vertex_index(True, ring + 1, sector)
            c = vertex_index(True, ring + 1, next_sector)
            d = vertex_index(True, ring, next_sector)
            faces.extend(((a, c, b), (a, d, c)))
        front_a = vertex_index(False, RINGS, sector)
        front_b = vertex_index(False, RINGS, next_sector)
        back_a = vertex_index(True, RINGS, sector)
        back_b = vertex_index(True, RINGS, next_sector)
        faces.extend(((front_a, back_a, back_b), (front_a, back_b, front_b)))

    output = Path(__file__).with_name("dish.obj")
    with output.open("w", encoding="ascii") as file:
        file.write("# Original simplified shallow reflector mesh for the target satellite.\n")
        for x, y, z in vertices:
            file.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for a, b, c in faces:
            file.write(f"f {a} {b} {c}\n")
    print(f"Wrote {output}: {len(vertices)} vertices, {len(faces)} triangles")


if __name__ == "__main__":
    main()
