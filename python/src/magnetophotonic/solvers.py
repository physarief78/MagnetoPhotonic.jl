"""Settings of the three solvers. All of them accept the same `MaxwellModel`."""

from numbers import Real

import numpy as np

from ._julia import JuliaObject, corners, rows

__all__ = ["ADER_LTS", "AnisotropicSubpixel", "HybridFDTD_DGTD", "NodalDGTD", "RefinementPolicy", "RungeKutta",
           "SheetFilmGSTC", "TetrahedronMesh", "TriangleMesh", "VolumeAverage", "VolumetricFilm", "YeeFDTD"]


class YeeFDTD(JuliaObject):
    """Finite differences on a Yee grid, in one, two or three dimensions.

    Parameters
    ----------
    dx : float or sequence
        Size of the cells (m): one value for all axes, or one entry for each axis. An entry can also be an array of
        node positions from 0 to the size of the scene, which creates a graded axis.
    courant : float, optional
        Time step relative to the stability limit in vacuum (default 0.99).
    subpixel : VolumeAverage or AnisotropicSubpixel, optional
        Treatment of interfaces that cross cells.
    whole_cell_metals : bool, optional
        Whether curved or slanted metal surfaces follow the cells, which avoids mixed cells (default False).
    """

    def __init__(self, *, dx, courant=None, subpixel=None, whole_cell_metals=None):
        self._create(dx=_spacings(dx), courant=courant, subpixel=subpixel, whole_cell_metals=whole_cell_metals)


class VolumeAverage(JuliaObject):
    """Averages the permittivity over the volume of each cell, the default of `YeeFDTD`."""

    def __init__(self):
        self._create()


class AnisotropicSubpixel(JuliaObject):
    """Averages the permittivity as a tensor at interfaces between media without poles.

    This treatment is recommended for dielectric waveguides and resonators, where it converges faster than
    `VolumeAverage`.
    """

    def __init__(self):
        self._create()


class NodalDGTD(JuliaObject):
    """The nodal discontinuous Galerkin method on a mesh of triangles (2D) or tetrahedra (3D).

    Parameters
    ----------
    mesh : TriangleMesh or TetrahedronMesh
    degree : int, optional
        Degree of the polynomials in each element (default 4).
    courant : float, optional
        Time step relative to the estimated stability limit (default 0.9).
    boundary : {"auto", "conductor", "absorbing"}, optional
        Outer faces of the mesh. By default, they absorb behind an absorbing layer and conduct elsewhere.
    film : SheetFilmGSTC or VolumetricFilm, optional
        Treatment of thin films.
    stepper : RungeKutta or ADER_LTS, optional
        Time stepping, by default `RungeKutta()`.
    refinement : RefinementPolicy, optional
        Adapts the mesh to the fields during the run.
    """

    def __init__(self, *, mesh, degree=None, courant=None, boundary=None, film=None, stepper=None, refinement=None):
        self._create(mesh=mesh, degree=degree, courant=courant, boundary=boundary, film=film, stepper=stepper,
                     refinement=refinement)


class HybridFDTD_DGTD(JuliaObject):
    """A Yee grid that covers the scene, coupled in both directions to a DG mesh inside a box.

    Parameters
    ----------
    yee : YeeFDTD
    dg : NodalDGTD
        Its mesh fills the box, in coordinates of the scene or relative to the first corner of the box.
    box : pair of corners
        `((x0, ...), (x1, ...))` (m), moved to the nearest nodes of the grid.
    padding : int, optional
        Width of the coupling zone inside the box in cells of the grid (at least 2, default 3).
    """

    def __init__(self, *, yee, dg, box, padding=None):
        self._create(yee=yee, dg=dg, box=corners(box), padding=padding)


class _Mesh(JuliaObject):
    _corners = 0

    def __init__(self, points, elements):
        points = rows(points, "points", (self._corners - 1,))
        elements = rows(elements, "the list of elements", (self._corners,))
        index = elements.array
        if index.dtype.kind not in "iu":
            raise TypeError("the vertices of elements are given by integers")
        if index.size and (index.min() < 0 or index.max() >= len(points.array)):
            raise ValueError(f"an element refers to a point outside 0 to {len(points.array) - 1}")
        elements.array = index.astype(np.int64) + 1  # Julia counts from one
        self._create(points, elements)
        self._given = ((points.array, index), {})


class TriangleMesh(_Mesh):
    """A mesh of triangles for `NodalDGTD` in 2D.

    No triangle may contain two media. Edges between points on the circle of a 2D `Sphere` are bent onto it.

    Parameters
    ----------
    points : array of the shape (n, 2)
        Coordinates of the vertices (m).
    triangles : integer array of the shape (m, 3)
        Vertices of each triangle, as indices that count from 0, in either orientation.
    """

    _corners = 3


class TetrahedronMesh(_Mesh):
    """A mesh of tetrahedra for `NodalDGTD` in 3D.

    No tetrahedron may contain two media. Faces on a sphere or on the side of a cylinder are bent onto it.

    Parameters
    ----------
    points : array of the shape (n, 3)
        Coordinates of the vertices (m).
    tetrahedra : integer array of the shape (m, 4)
        Vertices of each tetrahedron, as indices that count from 0, in either orientation.
    """

    _corners = 4


class SheetFilmGSTC(JuliaObject):
    """Represents films of at most `max_thickness` (m, default 20 nm) as sheets without elements across them.

    The mesh has to leave the layer of the film empty.
    """

    def __init__(self, *, max_thickness=None):
        self._create(max_thickness=max_thickness)


class VolumetricFilm(JuliaObject):
    """Resolves films of at most `max_thickness` (m, default 20 nm) by `layers` (default 1) of flat elements."""

    def __init__(self, *, layers=None, max_thickness=None):
        self._create(layers=layers, max_thickness=max_thickness)


class RungeKutta(JuliaObject):
    """One time step for all elements, which the smallest of them determines. This is the default of `NodalDGTD`."""

    def __init__(self):
        self._create()


class ADER_LTS(JuliaObject):
    """A time step for each element according to its size.

    Local steps reduce the computing time if a few elements are much smaller than the others.

    Parameters
    ----------
    levels : int, optional
        Largest number of different steps, each half as long as the one before (default 8).
    overhead : int, optional
        Time required to start the kernels of one level, in updates of elements (default 200).
    """

    def __init__(self, *, levels=None, overhead=None):
        self._create(levels=levels, overhead=overhead)


class RefinementPolicy(JuliaObject):
    """Splits and merges elements during a run according to the fields, together with `stepper=ADER_LTS()`.

    Parameters
    ----------
    tolerance : float, optional
        Largest share of the highest polynomial degree in the fields of an element (default 1e-2).
    halvings : int, optional
        How often an edge of the given mesh can be halved (default 3).
    every : int, optional
        Number of steps between decisions (default 4).
    amplitude : float, optional
        Scale of the field (V/m), which has to be given if the source is a `PointDipole`.
    max_elements : int, optional
    """

    def __init__(self, *, tolerance=None, halvings=None, every=None, amplitude=None, max_elements=None):
        self._create(tolerance=tolerance, halvings=halvings, every=every, amplitude=amplitude,
                     max_elements=max_elements)


def _spacings(dx):
    """One number, or a tuple of numbers and of arrays of node positions."""
    if isinstance(dx, Real):
        return dx
    return tuple(entry if isinstance(entry, Real) else np.asarray(entry, dtype=float) for entry in dx)
