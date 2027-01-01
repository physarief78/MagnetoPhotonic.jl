"""Each Python class creates the same Julia object as the corresponding Julia code."""

import inspect

import numpy as np
import pytest

import magnetophotonic as mp


def metal():
    return mp.Medium("metal", eps_inf=2.0, poles=[mp.Drude(omega_p=1.2e16, gamma=1e14)])


def glass():
    return mp.Medium("glass", eps_inf=2.25)


def wave():
    return mp.PlaneWave(wavelength=600e-9, duration=5e-15, direction="z", polarization="y")


TRIANGLES = ([(0, 0), (1e-6, 0), (1e-6, 1e-6), (0, 1e-6)], [(0, 1, 2), (0, 2, 3)])
TETRAHEDRON = (np.vstack([np.zeros(3), np.eye(3)]) * 1e-6, [(0, 1, 2, 3)])

PAIRS = {
    "Medium": [
        (lambda: mp.Medium("air"), 'Medium("air")'),
        (lambda: mp.Medium("m", eps_inf=3, poles=mp.Drude(omega_p=1e16, gamma=1e14)),
         'Medium("m"; eps_inf = 3, poles = (Drude(omega_p = 1e16, gamma = 1e14),))'),
        (lambda: mp.vacuum, "vacuum"),
    ],
    "Drude": [(lambda: mp.Drude(omega_p=1e16, gamma=1e14, omega_c=2e12),
               "Drude(omega_p = 1e16, gamma = 1e14, omega_c = 2e12)")],
    "Lorentz": [(lambda: mp.Lorentz(delta_eps=1.5, omega_0=4e15, gamma=3e14, omega_c=1e12),
                 "Lorentz(delta_eps = 1.5, omega_0 = 4e15, gamma = 3e14, omega_c = 1e12)")],
    "CriticalPoint": [(lambda: mp.CriticalPoint(amplitude=0.9, phase=-np.pi / 4, omega=4e15, gamma=8e14),
                       "CriticalPoint(amplitude = 0.9, phase = -pi/4, omega = 4e15, gamma = 8e14)")],
    "Scene": [
        (lambda: mp.Scene(size=2e-6, background=glass()), "Scene(size = 2e-6, background = glass)"),
        (lambda: mp.Scene([mp.Sphere(metal(), center=(1e-6, 1e-6), radius=1e-7)], size=[2e-6, 2e-6]),
         "add!(Scene(size = (2e-6, 2e-6)), Sphere(metal; center = (1e-6, 1e-6), radius = 1e-7))"),
        (lambda: mp.Scene(size=(1e-6,) * 3).add(mp.Slab(glass(), start=0, stop=5e-7, axis="z")),
         "add!(Scene(size = (1e-6, 1e-6, 1e-6)), Slab(glass; from = 0, to = 5e-7, axis = :z))"),
    ],
    "Scene1D": [(lambda: mp.Scene1D([mp.Slab(glass(), start=1e-6, stop=2e-6)], length=3e-6, background=mp.vacuum),
                 "add!(Scene1D(length = 3e-6, background = vacuum), Slab(glass; from = 1e-6, to = 2e-6))")],
    "Slab": [(lambda: mp.Slab(metal(), start=1e-7, stop=2e-7, axis="y"),
              "Slab(metal; from = 1e-7, to = 2e-7, axis = :y)")],
    "Box": [(lambda: mp.Box(metal(), start=(0, 1e-7), stop=np.array([1e-7, 3e-7])),
             "Box(metal; from = (0, 1e-7), to = (1e-7, 3e-7))")],
    "Sphere": [(lambda: mp.Sphere(metal(), center=[1e-6, 2e-6, 3e-6], radius=1e-7),
                "Sphere(metal; center = (1e-6, 2e-6, 3e-6), radius = 1e-7)")],
    "Cylinder": [(lambda: mp.Cylinder(metal(), center=(1e-6, 2e-6, 3e-6), radius=1e-7, axis="x", height=5e-7),
                  "Cylinder(metal; center = (1e-6, 2e-6, 3e-6), radius = 1e-7, axis = :x, height = 5e-7)")],
    "Polygon": [(lambda: mp.Polygon(glass(), points=[(0, 0), (2e-6, 0), (1e-6, 1e-6)], axis="y", start=0, stop=2e-7),
                 "Polygon(glass; points = [(0, 0), (2e-6, 0), (1e-6, 1e-6)], axis = :y, from = 0, to = 2e-7)")],
    "Strip": [
        (lambda: mp.Strip(glass(), path=mp.cosine_bend((0, 0), (5e-6, 1e-6), segments=12), width=4e-7),
         "Strip(glass; path = cosine_bend((0, 0), (5e-6, 1e-6); segments = 12), width = 4e-7)"),
        (lambda: mp.Strip(glass(), path=[(0, 0), (1e-6, 0), (3e-6, 1e-6)], width=[4e-7, 3e-7, 2e-7], axis="z",
                          start=1e-7, stop=3e-7),
         "Strip(glass; path = [(0, 0), (1e-6, 0), (3e-6, 1e-6)], width = [4e-7, 3e-7, 2e-7], axis = :z, from = 1e-7, to = 3e-7)"),
    ],
    "DesignRegion": [(lambda: mp.DesignRegion(glass(), start=(0, 0), stop=(4e-7, 2e-7),
                                              density=np.arange(8).reshape(4, 2) / 8, radius=6e-8, steepness=4),
                      "DesignRegion(glass; from = (0, 0), to = (4e-7, 2e-7), density = [0 1; 2 3; 4 5; 6 7] / 8, radius = 6e-8, steepness = 4)")],
    "MaxwellModel": [(lambda: mp.MaxwellModel(mp.Scene(size=1e-6), terms=mp.LinearMaxwell(),
                                              boundaries=[mp.MurBoundary()], monitors={"e": mp.EnergyLedger(every=5)}),
                      "MaxwellModel(Scene(size = 1e-6); terms = (LinearMaxwell(),), boundaries = (MurBoundary(),), monitors = (e = EnergyLedger(every = 5),))")],
    "LinearMaxwell": [(lambda: mp.LinearMaxwell(), "LinearMaxwell()")],
    "DispersivePoles": [(lambda: mp.DispersivePoles(damping_scale="heat"), "DispersivePoles(damping_scale = :heat)")],
    "VoigtGyrotropy": [(lambda: mp.VoigtGyrotropy(magnetization=(0, 0, 1)),
                        "VoigtGyrotropy(magnetization = (0, 0, 1))"),
                       (lambda: mp.VoigtGyrotropy(magnetization=mp.MagneticState()),
                        "VoigtGyrotropy(magnetization = MagneticState())"),
                       (lambda: mp.VoigtGyrotropy(), "VoigtGyrotropy()")],
    "Ferrimagnet": [
        (lambda: mp.Ferrimagnet(), "Ferrimagnet()"),
        (lambda: mp.Ferrimagnet(curie_temperature=550, ambient_temperature=290, electron_heat=310, lattice_heat=2e6,
                                spin_heat=(4e4, 1e4), electron_lattice=5e17, demagnetization_time=[1e-13, 4e-13],
                                recovery_time=np.array([2e-12, 3e-12]), cooling_time=4e-11, saturation=(1e6, 5e5),
                                moment=(2, 7), spin=(1, 3.5), damping=(0.1, 0.2), exchange=(3e-21, 1e-21, -4e-21),
                                anisotropy=(1e4, 2e4), optical_weight=(1, 0.2), switching=False),
         "Ferrimagnet(curie_temperature = 550, ambient_temperature = 290, electron_heat = 310, lattice_heat = 2e6, spin_heat = (4e4, 1e4), electron_lattice = 5e17, demagnetization_time = (1e-13, 4e-13), recovery_time = (2e-12, 3e-12), cooling_time = 4e-11, saturation = (1e6, 5e5), moment = (2, 7), spin = (1, 3.5), damping = (0.1, 0.2), exchange = (3e-21, 1e-21, -4e-21), anisotropy = (1e4, 2e4), optical_weight = (1, 0.2), switching = false)"),
    ],
    "FourTemperatureLLB": [
        (lambda: mp.FourTemperatureLLB(metal(), easy_axis="z"), "FourTemperatureLLB(metal; easy_axis = :z)"),
        (lambda: mp.FourTemperatureLLB(metal(), easy_axis="x", magnet=mp.Ferrimagnet(switching=False), cell=(1e-8, 2e-8, 3e-8),
                                       every=4, step=2e-16, initial="down", noise=True, seed=7, smooth=True),
         "FourTemperatureLLB(metal; easy_axis = :x, magnet = Ferrimagnet(switching = false), cell = (1e-8, 2e-8, 3e-8), every = 4, step = 2e-16, initial = :down, noise = true, seed = 7, smooth = true)"),
        (lambda: mp.FourTemperatureLLB(metal(), easy_axis="x", initial=mp.MagneticState(cells=2)),
         "FourTemperatureLLB(metal; easy_axis = :x, initial = MagneticState(cells = 2))"),
    ],
    "DynamicLLG": [
        (lambda: mp.DynamicLLG(glass(), saturation=8e5, damping=0.01, cell=5e-9),
         "DynamicLLG(glass; saturation = 8e5, damping = 0.01, cell = 5e-9)"),
        (lambda: mp.DynamicLLG(glass(), saturation=8e5, damping=0.01, cell=(5e-9, 1e-8, 1e-8), initial=(1, 0, 0.1),
                               energies=[mp.Zeeman([0, 0, 0.1]), mp.Exchange(1.3e-11)], demagnetization=(0, 0, 1),
                               temperature=300, gyromagnetic_ratio=1.8e11, seed=3),
         "DynamicLLG(glass; saturation = 8e5, damping = 0.01, cell = (5e-9, 1e-8, 1e-8), initial = (1, 0, 0.1), energies = (Zeeman((0, 0, 0.1)), Exchange(1.3e-11)), demagnetization = (0, 0, 1), temperature = 300, gyromagnetic_ratio = 1.8e11, seed = 3)"),
        (lambda: mp.DynamicLLG(glass(), saturation=8e5, damping=0.01, cell=5e-9, energies=mp.Zeeman((0, 0, 1)),
                               initial=mp.SpinState(saturation=8e5, damping=0.01, cell=5e-9)),
         "DynamicLLG(glass; saturation = 8e5, damping = 0.01, cell = 5e-9, energies = Zeeman((0, 0, 1)), initial = SpinState(saturation = 8e5, damping = 0.01, cell = 5e-9))"),
    ],
    "Zeeman": [(lambda: mp.Zeeman((0, 0.1, 0.2)), "Zeeman((0, 0.1, 0.2))")],
    "UniaxialAnisotropy": [
        (lambda: mp.UniaxialAnisotropy(1e4, axis="z"), "UniaxialAnisotropy(1e4; axis = :z)"),
        (lambda: mp.UniaxialAnisotropy(-1e4, axis=[1, 1, 0]), "UniaxialAnisotropy(-1e4; axis = (1, 1, 0))"),
    ],
    "Exchange": [(lambda: mp.Exchange(1.3e-11), "Exchange(1.3e-11)")],
    "InverseFaradayTorque": [(lambda: mp.InverseFaradayTorque(metal(), strength=2e-16, wavelength=8e-7),
                              "InverseFaradayTorque(metal; strength = 2e-16, wavelength = 8e-7)")],
    "MagneticState": [
        (lambda: mp.MagneticState(), "MagneticState()"),
        (lambda: mp.MagneticState(mp.Ferrimagnet(curie_temperature=500), cells=3, volume=1e-25, initial="demagnetized", seed=4),
         "MagneticState(Ferrimagnet(curie_temperature = 500); cells = 3, volume = 1e-25, initial = :demagnetized, seed = 4)"),
    ],
    "SpinState": [
        (lambda: mp.SpinState(saturation=8e5, damping=0.01, cell=5e-9, count=(2, 3, 1), periodic=(True, False, False),
                              energies=mp.Exchange(1e-11), initial=(0, 1, 1), demagnetization=(0, 0, 1), temperature=10,
                              gyromagnetic_ratio=1.8e11, seed=5),
         "SpinState(saturation = 8e5, damping = 0.01, cell = 5e-9, count = (2, 3, 1), periodic = (true, false, false), energies = Exchange(1e-11), initial = (0, 1, 1), demagnetization = (0, 0, 1), temperature = 10, gyromagnetic_ratio = 1.8e11, seed = 5)"),
    ],
    "MagnetTrace": [(lambda: mp.MagnetTrace(position=(1e-6, 0), every=3), "MagnetTrace(position = (1e-6, 0), every = 3)")],
    "MagnetSnapshot": [(lambda: mp.MagnetSnapshot(after=1e-12, step=2e-15), "MagnetSnapshot(after = 1e-12, step = 2e-15)")],
    "GmshMesher": [
        (lambda: mp.GmshMesher(), "GmshMesher()"),
        (lambda: mp.GmshMesher(h_max=1e-7, h_min=1e-9, h_media={glass(): 5e-8}, curvature_grading=32, growth=0.2, refine_pml=False),
         "GmshMesher(h_max = 1e-7, h_min = 1e-9, h_media = (glass => 5e-8,), curvature_grading = 32, growth = 0.2, refine_pml = false)"),
    ],
    "PlaneWavePulse": [
        (lambda: mp.PlaneWavePulse(wavelength=8e-7, duration=5e-15, position=1e-6),
         "PlaneWavePulse(wavelength = 8e-7, duration = 5e-15, position = 1e-6)"),
        (lambda: mp.PlaneWavePulse(wavelength=8e-7, duration=5e-15, position=1e-6, axis="y", polarization="x",
                                   amplitude=2.0, delay=1e-14, box=((0, 0), (1e-6, 2e-6))),
         "PlaneWavePulse(wavelength = 8e-7, duration = 5e-15, position = 1e-6, axis = :y, polarization = :x, amplitude = 2.0, delay = 1e-14, box = ((0, 0), (1e-6, 2e-6)))"),
        (lambda: mp.PlaneWavePulse(wavelength=8e-7, duration=5e-15, position=1e-6, sphere=([0, 0, 0], 1e-6)),
         "PlaneWavePulse(wavelength = 8e-7, duration = 5e-15, position = 1e-6, sphere = ((0, 0, 0), 1e-6))"),
    ],
    "PointDipole": [(lambda: mp.PointDipole(position=[1e-6, 2e-6], polarization="x", wavelength=8e-7, duration=5e-15,
                                            moment=1e-20, delay=2e-14),
                     "PointDipole(position = (1e-6, 2e-6), polarization = :x, wavelength = 8e-7, duration = 5e-15, moment = 1e-20, delay = 2e-14)")],
    "PlaneWave": [
        (lambda: mp.PlaneWave(wavelength=6e-7, duration=5e-15, direction="x", polarization=(0, 1, 1j)),
         "PlaneWave(wavelength = 6e-7, duration = 5e-15, direction = :x, polarization = (0, 1, im))"),
        (lambda: mp.PlaneWave(wavelength=6e-7, duration=5e-15, direction=(0.5, 0.25), polarization="z", amplitude=3.0,
                              delay=1e-14, origin=(0, 1e-6)),
         "PlaneWave(wavelength = 6e-7, duration = 5e-15, direction = (0.5, 0.25), polarization = :z, amplitude = 3.0, delay = 1e-14, origin = (0, 1e-6))"),
    ],
    "GaussianBeam": [(lambda: mp.GaussianBeam(wavelength=6e-7, duration=5e-15, direction="x", polarization="y",
                                              waist=1e-6, focus=(2e-6, 2e-6), amplitude=2.0, delay=1e-14),
                      "GaussianBeam(wavelength = 6e-7, duration = 5e-15, direction = :x, polarization = :y, waist = 1e-6, focus = (2e-6, 2e-6), amplitude = 2.0, delay = 1e-14)")],
    "HuygensSurfaceSource": [
        (lambda: mp.HuygensSurfaceSource(wave(), position=1e-7, axis="z"),
         "HuygensSurfaceSource(wave; position = 1e-7, axis = :z)"),
        (lambda: mp.HuygensSurfaceSource(wave(), box=((0, 0, 0), (1e-6, 1e-6, 1e-6))),
         "HuygensSurfaceSource(wave; box = ((0, 0, 0), (1e-6, 1e-6, 1e-6)))"),
        (lambda: mp.HuygensSurfaceSource(wave(), sphere=((0, 0, 0), 1e-6)),
         "HuygensSurfaceSource(wave; sphere = ((0, 0, 0), 1e-6))"),
    ],
    "ModePort": [
        (lambda: mp.ModePort(position=1e-6, axis="y", direction=-1, modes=2, window=(1e-6, 2e-6), index=1.5),
         "ModePort(position = 1e-6, axis = :y, direction = -1, modes = 2, window = (1e-6, 2e-6), index = 1.5)"),
        (lambda: mp.ModePort(position=1e-6, window=((0, 0), (1e-6, 2e-6))),
         "ModePort(position = 1e-6, window = ((0, 0), (1e-6, 2e-6)))"),
    ],
    "ModeSource": [(lambda: mp.ModeSource(mp.ModePort(position=1e-6, modes=2), wavelength=1.5e-6, duration=2e-14, mode=2,
                                          power=2.0, delay=1e-13),
                    "ModeSource(ModePort(position = 1e-6, modes = 2); wavelength = 1.5e-6, duration = 2e-14, mode = 2, power = 2.0, delay = 1e-13)")],
    "CPML": [
        (lambda: mp.CPML(thickness=1e-7), "CPML(thickness = 1e-7)"),
        (lambda: mp.CPML(thickness=1e-7, axes="xz", reflection=1e-6, order=4, kappa_max=2, alpha_max=1e12, alpha=1e13),
         "CPML(thickness = 1e-7, axes = (:x, :z), reflection = 1e-6, order = 4, kappa_max = 2, alpha_max = 1e12, alpha = 1e13)"),
    ],
    "SphericalPML": [(lambda: mp.SphericalPML(center=(0, 0, 0), inner_radius=1e-6, outer_radius=2e-6, reflection=1e-5,
                                              order=2, alpha=1e13),
                      "SphericalPML(center = (0, 0, 0), inner_radius = 1e-6, outer_radius = 2e-6, reflection = 1e-5, order = 2, alpha = 1e13)")],
    "Periodic": [(lambda: mp.Periodic("y", "x"), "Periodic(:y, :x)")],
    "BlochPeriodic": [
        (lambda: mp.BlochPeriodic(x=2e6, z=-1e6), "BlochPeriodic(x = 2e6, z = -1e6)"),
        (lambda: mp.BlochPeriodic(mp.PlaneWave(wavelength=6e-7, duration=5e-15, direction=(0.5, 0, 0.75), polarization="y"),
                                  "x", index=1.5),
         "BlochPeriodic(PlaneWave(wavelength = 6e-7, duration = 5e-15, direction = (0.5, 0, 0.75), polarization = :y), :x; index = 1.5)"),
    ],
    "MurBoundary": [(lambda: mp.MurBoundary(), "MurBoundary()")],
    "FluxSpectrum": [
        (lambda: mp.FluxSpectrum(position=1e-6, wavelengths=[6e-7, 7e-7], axis="z", field_domain="scattered",
                                 include_layers=True),
         "FluxSpectrum(position = 1e-6, wavelengths = [6e-7, 7e-7], axis = :z, field_domain = :scattered, include_layers = true)"),
        (lambda: mp.FluxSpectrum(box=((0, 0), (1e-6, 1e-6)), wavelengths=5e-7),
         "FluxSpectrum(box = ((0, 0), (1e-6, 1e-6)), wavelengths = [5e-7])"),
        (lambda: mp.FluxSpectrum(sphere=((0, 0), 1e-6), wavelengths=(5e-7,)),
         "FluxSpectrum(sphere = ((0, 0), 1e-6), wavelengths = (5e-7,))"),
    ],
    "NearToFarMonitor": [
        (lambda: mp.NearToFarMonitor(box=((0, 0), (1e-6, 1e-6)), wavelengths=[6e-7], directions=[(1, 0), (0, 2)],
                                     field_domain="scattered"),
         "NearToFarMonitor(box = ((0, 0), (1e-6, 1e-6)), wavelengths = [6e-7], directions = [(1.0, 0.0), (0.0, 2.0)], field_domain = :scattered)"),
        (lambda: mp.NearToFarMonitor(sphere=((0, 0, 0), 1e-6), wavelengths=[6e-7], directions=(0, 0, 1)),
         "NearToFarMonitor(sphere = ((0, 0, 0), 1e-6), wavelengths = [6e-7], directions = [(0.0, 0.0, 1.0)])"),
        (lambda: mp.NearToFarMonitor(position=1e-6, axis="z", wavelengths=[6e-7], orders=[(0, 0), (1, 0)]),
         "NearToFarMonitor(position = 1e-6, axis = :z, wavelengths = [6e-7], orders = [(0, 0), (1, 0)])"),
        (lambda: mp.NearToFarMonitor(position=1e-6, wavelengths=[6e-7], orders=[0, -1]),
         "NearToFarMonitor(position = 1e-6, wavelengths = [6e-7], orders = [0, -1])"),
    ],
    "FieldTrace": [(lambda: mp.FieldTrace(position=(1e-6, 0), component="Hz", every=3, capacity=100),
                    "FieldTrace(position = (1e-6, 0), component = :Hz, every = 3, capacity = 100)")],
    "FieldSpectrum": [(lambda: mp.FieldSpectrum(position=1e-6, wavelengths=[6e-7]),
                       "FieldSpectrum(position = 1e-6, wavelengths = [6e-7])")],
    "EnergyLedger": [
        (lambda: mp.EnergyLedger(every=7, box=((0, 0), (1e-6, 1e-6))),
         "EnergyLedger(every = 7, box = ((0, 0), (1e-6, 1e-6)))"),
        (lambda: mp.EnergyLedger(sphere=((0, 0), 1e-6)), "EnergyLedger(sphere = ((0, 0), 1e-6))"),
    ],
    "SParameterMonitor": [(lambda: mp.SParameterMonitor({"a": mp.ModePort(position=1e-6), "b": mp.ModePort(position=2e-6, direction=-1)},
                                                        wavelengths=[1.5e-6]),
                           "SParameterMonitor((a = ModePort(position = 1e-6), b = ModePort(position = 2e-6, direction = -1)); wavelengths = [1.5e-6])")],
    "YeeFDTD": [
        (lambda: mp.YeeFDTD(dx=1e-9), "YeeFDTD(dx = 1e-9)"),
        (lambda: mp.YeeFDTD(dx=(1e-9, np.linspace(0, 1e-6, 5)), courant=0.5, subpixel=mp.AnisotropicSubpixel(),
                            whole_cell_metals=True),
         "YeeFDTD(dx = (1e-9, [0, 2.5e-7, 5e-7, 7.5e-7, 1e-6]), courant = 0.5, subpixel = AnisotropicSubpixel(), whole_cell_metals = true)"),
    ],
    "VolumeAverage": [(lambda: mp.VolumeAverage(), "VolumeAverage()")],
    "AnisotropicSubpixel": [(lambda: mp.AnisotropicSubpixel(), "AnisotropicSubpixel()")],
    "TriangleMesh": [(lambda: mp.TriangleMesh(*TRIANGLES),
                      "TriangleMesh([(0, 0), (1e-6, 0), (1e-6, 1e-6), (0, 1e-6)], [(1, 2, 3), (1, 3, 4)])")],
    "TetrahedronMesh": [(lambda: mp.TetrahedronMesh(*TETRAHEDRON),
                         "TetrahedronMesh([(0, 0, 0), (1e-6, 0, 0), (0, 1e-6, 0), (0, 0, 1e-6)], [(1, 2, 3, 4)])")],
    "NodalDGTD": [(lambda: mp.NodalDGTD(), "NodalDGTD()"),
                  (lambda: mp.NodalDGTD(mesh=mp.GmshMesher(h_max=1e-7), degree=2), "NodalDGTD(mesh = GmshMesher(h_max = 1e-7), degree = 2)"),
                  (lambda: mp.NodalDGTD(mesh=mp.TriangleMesh(*TRIANGLES), degree=3, courant=0.8, boundary="absorbing",
                                        film=mp.VolumetricFilm(layers=2), stepper=mp.ADER_LTS(), refinement=mp.RefinementPolicy()),
                   "NodalDGTD(mesh = TriangleMesh([(0, 0), (1e-6, 0), (1e-6, 1e-6), (0, 1e-6)], [(1, 2, 3), (1, 3, 4)]), degree = 3, courant = 0.8, boundary = :absorbing, film = VolumetricFilm(layers = 2), stepper = ADER_LTS(), refinement = RefinementPolicy())")],
    "HybridFDTD_DGTD": [(lambda: mp.HybridFDTD_DGTD(yee=mp.YeeFDTD(dx=1e-8), box=((0, 0), (1e-6, 1e-6))),
                         "HybridFDTD_DGTD(yee = YeeFDTD(dx = 1e-8), box = ((0, 0), (1e-6, 1e-6)))"),
                        (lambda: mp.HybridFDTD_DGTD(yee=mp.YeeFDTD(dx=1e-8), dg=mp.NodalDGTD(mesh=mp.TriangleMesh(*TRIANGLES)),
                                                    box=((0, 0), (1e-6, 1e-6)), padding=4),
                         "HybridFDTD_DGTD(yee = YeeFDTD(dx = 1e-8), dg = NodalDGTD(mesh = TriangleMesh([(0, 0), (1e-6, 0), (1e-6, 1e-6), (0, 1e-6)], [(1, 2, 3), (1, 3, 4)])), box = ((0, 0), (1e-6, 1e-6)), padding = 4)")],
    "SheetFilmGSTC": [(lambda: mp.SheetFilmGSTC(max_thickness=1e-8), "SheetFilmGSTC(max_thickness = 1e-8)")],
    "VolumetricFilm": [(lambda: mp.VolumetricFilm(layers=3, max_thickness=1e-8),
                        "VolumetricFilm(layers = 3, max_thickness = 1e-8)")],
    "RungeKutta": [(lambda: mp.RungeKutta(), "RungeKutta()")],
    "ADER_LTS": [(lambda: mp.ADER_LTS(levels=4, overhead=100), "ADER_LTS(levels = 4, overhead = 100)")],
    "RefinementPolicy": [(lambda: mp.RefinementPolicy(tolerance=1e-3, halvings=2, every=8, amplitude=1.0, max_elements=5000),
                          "RefinementPolicy(tolerance = 1e-3, halvings = 2, every = 8, amplitude = 1.0, max_elements = 5000)")],
    "Float64Precision": [(lambda: mp.Float64Precision(), "Float64Precision()")],
    "MixedPrecision": [(lambda: mp.MixedPrecision(), "MixedPrecision()")],
    "OpticalUnits": [(lambda: mp.OpticalUnits(L0=2e-6, E0=3.0), "OpticalUnits(L₀ = 2e-6, E₀ = 3.0)")],
}

CLASSES = [name for name in mp.__all__ if isinstance(getattr(mp, name, None) if name != "vacuum" else None, type)
           and issubclass(getattr(mp, name), mp._julia.JuliaObject)]


@pytest.mark.parametrize("name", CLASSES)
def test_same_object(reference, name):
    for ours, theirs in PAIRS[name]:
        assert reference("same")(ours()._jl, reference(theirs)), theirs


@pytest.mark.parametrize("name", CLASSES)
def test_same_keywords(reference, name):
    """Each keyword of the Julia constructor is available in Python, apart from those listed here."""
    cls = getattr(mp, name)
    parameters = inspect.signature(cls.__init__).parameters
    ours = {cls._renamed.get(k, k) for k, p in parameters.items() if p.kind is p.KEYWORD_ONLY}
    theirs = {str(k) for k in reference("keywords")(name) if not str(k).endswith("...")}
    law = {"saturation", "damping", "energies", "demagnetization", "temperature", "gyromagnetic_ratio"}
    through_others = {                                  # keywords that Julia passes on as `axes...`, `kw...` or `law...`
        "DynamicLLG": law,
        "SpinState": law,
        "BlochPeriodic": {"x", "y", "z"},
        "NearToFarMonitor": {"wavelengths", "axis", "field_domain"},
    }.get(name, set())
    internal = {"tags"} if name.endswith("Mesh") else set()
    assert ours - through_others == theirs - internal


def test_comparison_finds_differences(reference):
    same = reference("same")
    a = mp.Medium("m", poles=[mp.Drude(omega_p=1e16, gamma=1e14)])
    assert same(a._jl, reference('Medium("m"; poles = (Drude(omega_p = 1e16, gamma = 1e14),))'))
    assert not same(a._jl, reference('Medium("m"; poles = (Drude(omega_p = 1e16, gamma = 2e14),))'))
    assert not same(a._jl, reference('Medium("n"; poles = (Drude(omega_p = 1e16, gamma = 1e14),))'))
    assert not same(a._jl, reference('Medium("m")'))


def test_repr():
    assert repr(mp.Slab(mp.Medium("a", eps_inf=2.0), start=0, stop=1e-6)) == \
        "Slab(Medium('a', eps_inf=2.0, poles=()), start=0, stop=1e-06)"
    assert repr(mp.Scene(size=1e-6)) == "Scene([], size=1e-06)"
    assert repr(mp.TriangleMesh(*TRIANGLES)) == "<TriangleMesh(4 points, 2 triangles)>"
    assert repr(mp.MagneticState(cells=2)) == "<MagneticState of 2 cells at 0 as>"


def test_subclass_of_a_user():
    class Gold(mp.Medium):
        def __init__(self):
            super().__init__("gold", eps_inf=9.5)

    assert mp.permittivity(Gold(), 1e15) == 9.5
