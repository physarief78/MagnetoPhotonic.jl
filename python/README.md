# magnetophotonic

The Python interface of [MagnetoPhotonic.jl](https://github.com/physarief78/MagnetoPhotonic.jl), which simulates light in nanostructures and magnetic
media in the time domain. Models are described in SI units and solved on Yee grids, on meshes of triangles or tetrahedra, or on a combination of both.
The simulations run in Julia, in the same process as Python, and return NumPy arrays.

```
pip install magnetophotonic
python -m magnetophotonic
```

The second command prepares Julia, which takes some minutes, and describes the installation. Without it, the first simulation performs this step.
NVIDIA cards, automatic meshes and restart files require further Julia packages, which `python -m magnetophotonic --add cuda gmsh hdf5` installs.

The same version can also be installed from the repository:

```
pip install "magnetophotonic @ git+https://github.com/physarief78/MagnetoPhotonic.jl@v1.0.0#subdirectory=python"
```

The following example computes the light transmitted through a gold film of 20 nm:

```python
import numpy as np
import magnetophotonic as mp

wavelengths = np.array([700e-9, 800e-9, 900e-9])
gold = mp.Medium("Au", eps_inf=1.1431, poles=[mp.Drude(omega_p=1.3202e16, gamma=1.0805e14)])
pulse = mp.PlaneWavePulse(wavelength=800e-9, duration=5e-15, position=1e-6)

model = mp.MaxwellModel(
    mp.Scene([mp.Slab(gold, start=2.0e-6, stop=2.02e-6)], size=4e-6),
    terms=[mp.LinearMaxwell(), mp.DispersivePoles()],
    sources=[pulse],
    boundaries=[mp.MurBoundary()],
    monitors={"ahead": mp.FluxSpectrum(position=3.2e-6, wavelengths=wavelengths)},
)
ws = mp.discretize(model, mp.YeeFDTD(dx=1e-9, courant=1.0))
r = ws.solve(tstop=100e-15)

r.ahead.flux / mp.incident_spectrum(pulse, wavelengths)     # array([0.1412, 0.1114, 0.0898])
```

The [guide](https://github.com/physarief78/MagnetoPhotonic.jl/blob/v1.0.0/docs/src/python.md) describes the interface, including magnets, meshes
and inverse design, and its differences from Julia. Three [notebooks](https://github.com/physarief78/MagnetoPhotonic.jl/tree/v1.0.0/python/notebooks) simulate a
gold film, switch a magnet with light and design a flat lens, and the folder [examples](https://github.com/physarief78/MagnetoPhotonic.jl/tree/v1.0.0/python/examples)
contains complete scripts. They require Matplotlib and SciPy.

## Development

In a clone of the repository, `pip install -e "python[test,examples]"` installs the Python package together with the Julia code of the clone. The tests compare
each class and complete simulations with Julia, in every digit. Those of cards, automatic meshes and restart files are skipped if the corresponding
Julia package is missing:

```
pytest python
```

## License

GPL-3.0-only
