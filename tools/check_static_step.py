#!/usr/bin/env python3
"""Check a cubic tetrahedron in two PolyFEM diagnostic VTU files.

Requires VTK's Python package. The files must contain rest points and a
"solution" point array with displacements. With no --element, the script
selects the cell identified by the "rejected_element" point mask.

The static criterion is det(dX/dxi) > threshold throughout the reference
tetrahedron. Exact rational Bernstein bounds certify positivity or yield a
nonpositive point witness for the cubic maps reconstructed from the saved
VTU values. Hitting the search budget yields an inconclusive result.
"""
import argparse
from collections import defaultdict
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, permutations
from math import comb, factorial, lcm, prod

VERTICES = [tuple(int(i == j) for j in range(4)) for i in range(4)]


def indices(degree):
    return [(degree - i - j - k, i, j, k)
            for i in range(degree + 1)
            for j in range(degree + 1 - i)
            for k in range(degree + 1 - i - j)]


def multinomial(index):
    return factorial(sum(index)) // prod(map(factorial, index))


def bernstein(index, barycentric):
    return multinomial(index) * prod(x**n for x, n in zip(barycentric, index))


def cubic_controls(nodes, points):
    """Recover cubic Bernstein control points from Lagrange samples."""
    basis = indices(3)
    matrix = [[bernstein(index, node) for index in basis] + list(point)
              for node, point in zip(nodes, points)]
    for i in range(len(basis)):
        pivot = next(j for j in range(i, len(basis)) if matrix[j][i])
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        matrix[i] = [value / matrix[i][i] for value in matrix[i]]
        for j, row in enumerate(matrix):
            if j != i and row[i]:
                matrix[j] = [x - row[i]*y for x, y in zip(row, matrix[i])]
    return dict(zip(basis, (row[-3:] for row in matrix)))


def add_indices(a, b):
    return tuple(x+y for x, y in zip(a, b))


def multiply(a, b):
    result = defaultdict(Fraction)
    for i, x in a.items():
        for j, y in b.items():
            result[add_indices(i, j)] += x*y
    return result


def jacobian_coefficients(controls):
    """Expand the determinant of the three quadratic derivative columns."""
    columns = [
        [{i: (controls[add_indices(i, axis)][d] - controls[add_indices(i, VERTICES[0])][d])
             * (3 * multinomial(i)) for i in indices(2)} for d in range(3)]
        for axis in VERTICES[1:]
    ]
    determinant = defaultdict(Fraction)
    for order in permutations(range(3)):
        sign = (-1)**sum(a > b for a, b in combinations(order, 2))
        term = multiply(multiply(columns[0][order[0]], columns[1][order[1]]), columns[2][order[2]])
        for index, value in term.items():
            determinant[index] += sign * value
    return {i: determinant[i] / multinomial(i) for i in indices(6)}


def replace_vertex(coefficients, keep, move):
    """Bisect an edge using midpoint blossom weights scaled uniformly by 2^6."""
    child = {}
    for index in coefficients:
        n = index[move]
        value = 0
        source = list(index)
        for k in range(n + 1):
            value += comb(n, k) * coefficients[tuple(source)]
            source[keep] += 1
            source[move] -= 1
        child[index] = value << (6 - n)
    return child


def static_check(coefficients, threshold, max_boxes):
    """Return validity and a violating barycentric point when available."""
    shifted = {i: value-threshold for i, value in coefficients.items()}
    denominator = lcm(*(value.denominator for value in shifted.values()))
    scaled = {i: int(value*denominator) for i, value in shifted.items()}
    vertices = [tuple(Fraction(x) for x in i) for i in VERTICES]
    corners = [tuple(6*x for x in i) for i in VERTICES]
    queue = [(min(scaled.values()), 0, 0, vertices, scaled)]
    created = 0
    for _ in range(max_boxes):
        if not queue:
            break
        lower, _, depth, vertices, bounds = heappop(queue)
        if lower > 0:
            continue
        for vertex, corner in zip(vertices, corners):
            if bounds[corner] <= 0:
                return "invalid", vertex
        i, j = max(combinations(range(4), 2),
                   key=lambda pair: sum((a-b)**2 for a, b in zip(vertices[pair[0]], vertices[pair[1]])))
        midpoint = tuple((a+b)/2 for a, b in zip(vertices[i], vertices[j]))
        for keep, move in ((i, j), (j, i)):
            child = replace_vertex(bounds, keep, move)
            lower = min(child.values())
            if lower <= 0:
                child_vertices = vertices.copy()
                child_vertices[move] = midpoint
                created += 1
                lower = Fraction(lower, 1 << (6 * (depth + 1)))
                heappush(queue, (lower, created, depth + 1, child_vertices, child))
    return ("inconclusive" if queue else "valid"), None


def read_grid(path):
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader

    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(path)
    reader.Update()
    grid = reader.GetOutput()
    if reader.GetErrorCode() or not grid.GetNumberOfCells():
        raise ValueError(f"Could not read tetrahedra from {path}")
    return grid


def marked_element(grid):
    mask = grid.GetPointData().GetArray("rejected_element")
    if mask is None:
        raise ValueError("Missing rejected_element marker. Supply --element.")
    matches = []
    for i in range(grid.GetNumberOfCells()):
        cell = grid.GetCell(i)
        if all(mask.GetTuple1(cell.GetPointId(j)) == 1 for j in range(cell.GetNumberOfPoints())):
            matches.append(i)
    if len(matches) != 1:
        raise ValueError(f"Expected one marked cell, found {len(matches)}. Supply --element.")
    return matches[0]


def read_element(grid, element):
    if not 0 <= element < grid.GetNumberOfCells():
        raise ValueError(f"Cell {element} is outside the grid.")
    cell = grid.GetCell(element)
    if not cell.IsA("vtkLagrangeTetra") or cell.GetNumberOfPoints() != 20:
        raise ValueError("Expected a high-order 20-node Lagrange tetrahedron.")
    displacement = grid.GetPointData().GetArray("solution")
    if displacement is None or displacement.GetNumberOfComponents() != 3:
        raise ValueError("Expected a three-component solution displacement array.")
    local = cell.GetParametricCoords()
    nodes, rest, deformed = [], [], []
    for j in range(20):
        xyz = tuple(Fraction(round(3*x), 3) for x in local[3*j:3*j+3])
        nodes.append((1-sum(xyz), *xyz))
        point = tuple(map(Fraction, cell.GetPoints().GetPoint(j)))
        u = tuple(map(Fraction, displacement.GetTuple3(cell.GetPointId(j))))
        rest.append(point)
        deformed.append(tuple(x+y for x, y in zip(point, u)))
    if sorted(nodes) != sorted(tuple(Fraction(x, 3) for x in i) for i in indices(3)):
        raise ValueError("Unexpected cubic tetrahedron node ordering.")
    return nodes, rest, deformed


def evaluate(coefficients, barycentric):
    return sum(value * bernstein(i, barycentric) for i, value in coefficients.items())


def derivative_columns(controls, point):
    return [
        [sum(3 * bernstein(i, point) *
             (controls[add_indices(i, axis)][d] - controls[add_indices(i, VERTICES[0])][d])
             for i in indices(2)) for d in range(3)]
        for axis in VERTICES[1:]
    ]


def crossing_bracket(accepted, rejected, point, threshold):
    """Bracket one crossing along the step at the fixed spatial witness."""
    start = derivative_columns(accepted, point)
    end = derivative_columns(rejected, point)
    lo, hi = Fraction(0), Fraction(1)
    for _ in range(30):
        t = (lo + hi) / 2
        a, b, c = [[x + t*(y-x) for x, y in zip(src, dst)] for src, dst in zip(start, end)]
        det = sum(a[i] * (b[j]*c[k] - b[k]*c[j]) for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
        if det > threshold:
            lo = t
        else:
            hi = t
    return lo, hi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("accepted", help="Accepted state VTU")
    parser.add_argument("rejected", help="Rejected trial VTU")
    parser.add_argument("--element", type=int, help="Zero-based VTK cell index")
    parser.add_argument("--threshold", type=Fraction, default=Fraction(0),
                        help="Minimum reference Jacobian determinant (default: 0)")
    parser.add_argument("--max-boxes", type=int, default=10000,
                        help="Maximum subdivision boxes per endpoint (default: 10000)")
    args = parser.parse_args()
    if args.max_boxes <= 0:
        parser.error("--max-boxes must be positive")
    try:
        rejected_grid = read_grid(args.rejected)
        element = args.element if args.element is not None else marked_element(rejected_grid)
        accepted = read_element(read_grid(args.accepted), element)
        rejected = read_element(rejected_grid, element)
        if accepted[:2] != rejected[:2]:
            raise ValueError("The accepted and rejected files have different rest points or node order.")
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Element {element}, static threshold {args.threshold}")
    controls = [cubic_controls(state[0], state[2]) for state in (accepted, rejected)]
    maps = [jacobian_coefficients(points) for points in controls]
    statuses = []
    witness = None
    for label, coefficients in zip(("Accepted", "Rejected"), maps):
        status, point = static_check(coefficients, args.threshold, args.max_boxes)
        statuses.append(status)
        print(f"{label}: {status}")
        if point is not None:
            determinant = evaluate(coefficients, point)
            if determinant > args.threshold:
                raise RuntimeError("Subdivision witness disagrees with the original polynomial.")
            print("  Barycentric witness:", ", ".join(map(str, point)))
            print(f"  det(dX/dxi): {float(determinant):.12g}")
        if label == "Rejected":
            witness = point
    if witness is not None:
        print(f"  Accepted determinant at the same point: {float(evaluate(maps[0], witness)):.12g}")
    if statuses == ["valid", "invalid"]:
        lo, hi = crossing_bracket(*controls, witness, args.threshold)
        print(f"  Threshold crossing at this point: alpha in [{float(lo):.10f}, {float(hi):.10f}]")
        print("Confirmed: the accepted element satisfies the static criterion and the rejected trial violates it.")
        return 0
    print("The saved pair did not establish a valid-to-invalid transition under this check.")
    return 2 if "inconclusive" in statuses else 1


if __name__ == "__main__":
    raise SystemExit(main())
