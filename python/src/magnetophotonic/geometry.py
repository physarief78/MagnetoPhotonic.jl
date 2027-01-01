"""The scene and its shapes. All lengths are in metres."""

from numbers import Real

import numpy as np

from ._julia import JuliaObject, bridge, construct, evaluate, numbers, point, rows, several

__all__ = ["Box", "Cylinder", "DesignRegion", "Polygon", "Scene", "Scene1D", "Slab", "Sphere", "Strip",
           "circular_bend", "cosine_bend"]


class Scene(JuliaObject):
    """The computational domain, which extends from 0 to `size` along each axis.

    Where shapes overlap, the shape added last takes precedence. A `DesignRegion` is an exception, because it mixes
    with the shapes below it.

    Parameters
    ----------
    shapes : sequence of shapes, optional
        The shapes in the order in which they are added.
    size : float or sequence of 1 to 3 floats
        Extent along x, y and z (m). Its length is the number of dimensions, and a number stands for 1D.
    background : Medium, optional
        The medium outside all shapes (default vacuum).
    """

    def __init__(self, shapes=(), *, size, background=None):
        self.shapes = []
        self._create(size=point(size, "size"), background=background)
        for shape in several(shapes):
            self.add(shape)

    def add(self, shape):
        """Add one shape on top of the others, and return the scene."""
        construct("add!", self, shape)
        self.shapes.append(shape)
        return self

    def __repr__(self):
        return super().__repr__().replace("(", f"({self.shapes!r}, ", 1)


class Scene1D(Scene):
    """A scene with the single axis x, which extends from 0 to `length` (m)."""

    def __init__(self, shapes=(), *, length, background=None):
        self.shapes = []
        self._create(length=length, background=background)
        for shape in several(shapes):
            self.add(shape)


class Slab(JuliaObject):
    """The layer between `start` and `stop` (m) along `axis`, unbounded along the other axes."""

    def __init__(self, medium, *, start, stop, axis=None):
        self._create(medium, start=start, stop=stop, axis=axis)


class Box(JuliaObject):
    """The box between the opposite corners `start` and `stop` (m), with one coordinate for each axis of the scene."""

    def __init__(self, medium, *, start, stop):
        self._create(medium, start=point(start, "start"), stop=point(stop, "stop"))


class Sphere(JuliaObject):
    """A sphere in a 3D scene, or a disk in a 2D scene, with the given `center` and `radius` (m)."""

    def __init__(self, medium, *, center, radius):
        self._create(medium, center=point(center, "center"), radius=radius)


class Cylinder(JuliaObject):
    """A circular cylinder along `axis` in a 3D scene, centred at `center` and of the given `radius` and `height` (m).

    By default, the axis is "z" and the height is unlimited.
    """

    def __init__(self, medium, *, center, radius, axis=None, height=None):
        self._create(medium, center=point(center, "center"), radius=radius, axis=axis, height=height)


class Polygon(JuliaObject):
    """The area inside a closed line, which in a 3D scene is the cross-section of a prism along `axis`.

    Parameters
    ----------
    medium : Medium
    points : array of the shape (n, 2)
        The corners (m), in either sense of rotation. In 3D, they contain the coordinates along the two axes across
        the prism, in the order x, y, z.
    axis : str, optional
        Direction of the prism (default "z").
    start, stop : float, optional
        Ends of the prism along `axis` (m), by default unlimited.
    """

    def __init__(self, medium, *, points, axis=None, start=None, stop=None):
        self._create(medium, points=rows(points, "points", (2,)), axis=axis, start=start, stop=stop)


class Strip(JuliaObject):
    """A waveguide of constant or varying width along a path.

    Parameters
    ----------
    medium : Medium
    path : array of the shape (n, 2)
        Points of the centre line (m). `cosine_bend` and `circular_bend` supply those of bends, and `numpy.vstack`
        joins several pieces.
    width : float or sequence of n floats
        One width (m), or one for each point of the path.
    axis, start, stop
        Direction and ends of the prism in a 3D scene, as for a `Polygon`.
    """

    def __init__(self, medium, *, path, width, axis=None, start=None, stop=None):
        width = width if isinstance(width, Real) else numbers(width)
        self._create(medium, path=rows(path, "path", (2,)), width=width, axis=axis, start=start, stop=stop)


class DesignRegion(JuliaObject):
    """A box that a medium fills partially, with the local fraction ρ between 0 and 1.

    At each point the permittivity is ρ ε_medium + (1 − ρ) ε_below, where ε_below belongs to the shapes added before.
    The region is available with `YeeFDTD`.

    Parameters
    ----------
    medium : Medium
    start, stop : sequence of floats
        Opposite corners (m).
    density : array
        Values from 0 to 1 at the centres of equal cells, with one dimension for each axis of the scene. An axis with
        a single value carries a uniform pattern, as if etched through a layer.
    radius : float, optional
        Radius (m) over which neighbouring values are averaged, which removes finer details.
    steepness : float, optional
        Strength with which the averages are driven towards 0 and 1 (default 0, no change).
    """

    def __init__(self, medium, *, start, stop, density, radius=None, steepness=None):
        self._create(medium, start=point(start, "start"), stop=point(stop, "stop"), density=np.asarray(density, dtype=float),
                     radius=radius, steepness=steepness)

    @property
    def fraction(self):
        """ρ at the centres of the cells, after averaging and steepening."""
        return bridge().field(self._jl, "fraction")


def cosine_bend(start, stop, *, segments=None):
    """The points (m) of an S-bend from `start` to `stop`, as an array of the shape (n, 2).

    The bend begins and ends along the first coordinate and therefore continues straight guides without a kink. Its
    second coordinate follows a cosine in `segments` pieces (default 60).
    """
    return evaluate("cosine_bend", point(start, "start"), point(stop, "stop"), segments=segments)


def circular_bend(center, radius, start, stop, *, segments=None):
    """The points (m) of an arc about `center`, from the angle `start` to the angle `stop` (rad).

    The result has the shape (n, 2). By default, one segment covers at most 0.05 rad.
    """
    return evaluate("circular_bend", point(center, "center"), radius, start, stop, segments=segments)
