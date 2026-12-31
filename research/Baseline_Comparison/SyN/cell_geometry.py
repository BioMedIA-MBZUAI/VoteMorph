from itertools import permutations


TETRAHEDRA = []
for order in permutations(range(3)):
    vertices = [(0, 0, 0)]
    current = [0, 0, 0]
    for axis in order:
        current = current.copy()
        current[axis] = 1
        vertices.append(tuple(current))
    inversions = sum(order[i] > order[j] for i in range(3) for j in range(i + 1, 3))
    TETRAHEDRA.append((tuple(vertices), (-1) ** inversions))


def corner_slices(corner):
    return tuple(slice(offset, None if offset else -1) for offset in corner)


def determinant_columns(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1]) -
            a[1] * (b[0] * c[2] - b[2] * c[0]) +
            a[2] * (b[0] * c[1] - b[1] * c[0]))
