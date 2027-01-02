"""Generated, stored and moved meshes are those of Julia, and so are the results on them."""

import subprocess
import sys

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import compare, disk

pytestmark = pytest.mark.usefixtures("gmsh")


def assert_same_mesh(reference, ours, theirs):
    assert reference("(a, b) -> a.points == b.points && MP.simplices(a) == MP.simplices(b)")(ours._jl, theirs)


def test_gmsh_after_hashlib():
    """Start fresh so other tests cannot have loaded both OpenSSL libraries already."""
    code = """
import hashlib
from magnetophotonic._julia import require
require("gmsh")
import ssl
ssl.create_default_context()
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_generated_mesh(reference, tmp_path):
    glass = mp.Medium("glass", eps_inf=2.25)
    path = tmp_path / "a mesh.msh"
    mesh = mp.generate_mesh(disk(), mp.GmshMesher(h_max=1e-7, h_media={glass: 4e-8}), degree=3, save=path)
    assert isinstance(mesh, mp.TriangleMesh)
    assert_same_mesh(reference, mesh, reference("generate_mesh(disk(), GmshMesher(h_max = 1e-7, h_media = (glass => 4e-8,)); degree = 3)"))

    points, triangles = mesh.points, mesh.elements
    assert points.shape[1] == 2 and triangles.shape[1] == 3 and triangles.min() == 0 and triangles.max() == len(points) - 1
    centres = points[triangles].mean(axis=1)
    inside = np.hypot(*(centres - 0.5e-6).T) < 0.22e-6
    assert np.array_equal(mesh.media == "glass", inside) and set(mesh.media) == {"glass", "vacuum"}
    assert mp.TriangleMesh(points, triangles).media is None
    assert np.array_equal(mp.TriangleMesh(points, triangles).elements, triangles)

    assert_same_mesh(reference, mp.read_msh(path), reference("p -> read_msh(String(p))")(str(path)))
    scaled = mp.read_msh(path, scale=2, regions={1: glass, 2: "vacuum"})
    assert np.allclose(scaled.points, 2 * points, rtol=1e-12)


def test_moved_mesh(reference):
    mesh = mp.generate_mesh(disk())
    moved = mp.moved_mesh(mesh, disk(), disk(0.23e-6))
    assert_same_mesh(reference, moved, reference("moved_mesh(generate_mesh(disk()), disk(), disk(0.23e-6))"))
    assert np.array_equal(moved.elements, mesh.elements) and not np.array_equal(moved.points, mesh.points)


def test_automatic_mesh(reference):
    ws = mp.discretize(disk(), mp.NodalDGTD(degree=3), verbose=False)
    compare(reference, ws, 6e-15, "discretize(disk(), NodalDGTD(degree = 3); verbose = false)")


def test_automatic_mesh_in_the_hybrid_solver(reference):
    settings = mp.HybridFDTD_DGTD(yee=mp.YeeFDTD(dx=2e-8), box=((0.2e-6, 0.2e-6), (0.8e-6, 0.8e-6)))
    model = disk()
    model = mp.MaxwellModel(model.scene, terms=[mp.LinearMaxwell()], sources=[
        mp.PointDipole(position=(0.5e-6, 0.9e-6), polarization="x", wavelength=600e-9, duration=3e-15, moment=1e-20)])
    compare(reference, mp.discretize(model, settings, verbose=False), 6e-15, """discretize(MaxwellModel(disk().scene;
        terms = (LinearMaxwell(),), sources = (PointDipole(position = (0.5e-6, 0.9e-6), polarization = :x, wavelength = 600e-9, duration = 3e-15, moment = 1e-20),)),
        HybridFDTD_DGTD(yee = YeeFDTD(dx = 2e-8), box = ((0.2e-6, 0.2e-6), (0.8e-6, 0.8e-6))); verbose = false)""")


def test_sheet_of_a_magnet_in_3d(reference):
    """Tetrahedra around a film without thickness, whose magnet absorbs a pulse."""
    cell = 1e-7
    gdfeco = mp.Medium("GdFeCo", eps_inf=4.5, poles=[mp.Drude(omega_p=1e16, gamma=1e15, omega_c=-5e13)])
    model = mp.MaxwellModel(
        mp.Scene([mp.Slab(gdfeco, start=3e-7, stop=3.08e-7)], size=(6e-7, cell, cell)),
        terms=[mp.LinearMaxwell(), mp.DispersivePoles(), mp.FourTemperatureLLB(gdfeco, easy_axis="x", cell=cell), mp.VoigtGyrotropy()],
        sources=[mp.PlaneWavePulse(wavelength=8e-7, duration=3e-15, position=2e-7, amplitude=5e8)],
        boundaries=[mp.Periodic("y", "z")], monitors={"m": mp.MagnetTrace()})
    settings = mp.NodalDGTD(mesh=mp.GmshMesher(h_max=cell), degree=2, film=mp.SheetFilmGSTC())
    r = compare(reference, mp.discretize(model, settings, verbose=False), 8e-15, """begin
        c = 1e-7; g = Medium("GdFeCo"; eps_inf = 4.5, poles = (Drude(omega_p = 1e16, gamma = 1e15, omega_c = -5e13),))
        discretize(MaxwellModel(add!(Scene(size = (6e-7, c, c)), Slab(g; from = 3e-7, to = 3.08e-7));
            terms = (LinearMaxwell(), DispersivePoles(), FourTemperatureLLB(g; easy_axis = :x, cell = c), VoigtGyrotropy()),
            sources = (PlaneWavePulse(wavelength = 8e-7, duration = 3e-15, position = 2e-7, amplitude = 5e8),),
            boundaries = (Periodic(:y, :z),), monitors = (; m = MagnetTrace())),
            NodalDGTD(mesh = GmshMesher(h_max = c), degree = 2, film = SheetFilmGSTC()); verbose = false)
    end""")
    assert r.m.absorbed[-1] > 0
