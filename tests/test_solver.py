"""验证求解与输出，并在参考求解器可用时执行数值对照。"""
import contextlib
from importlib.util import find_spec, module_from_spec, spec_from_file_location
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from matplotlib.axes import Axes
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
sys.dont_write_bytecode = True
import cylinder_lbm as simple
import config
import solver

REFERENCE_PATH = BASE.parent / 'cylinder_uniform_20261012' / 'cylinder_lbm.py'
reference = None
if REFERENCE_PATH.is_file() and find_spec('numba') is not None:
    os.environ.setdefault('NUMBA_CACHE_DIR', str(BASE / 'results' / 'reference_cache'))
    spec = spec_from_file_location('cylinder_reference', REFERENCE_PATH)
    reference = module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)


class SolverTests(unittest.TestCase):
    @unittest.skipUnless(reference is not None, '需要同级参考求解器和 Numba')
    def test_equilibrium_and_direction_order(self):
        np.testing.assert_array_equal(solver.cxs, reference.CX)
        np.testing.assert_array_equal(solver.cys, reference.CY)
        np.testing.assert_array_equal(solver.opposite, reference.OPP)
        rho = np.array([1.0, 1.01])
        ux, uy = np.array([.03, -.01]), np.array([.02, -.005])
        F = solver.equilibrium(rho, ux, uy)
        np.testing.assert_allclose(F, reference.equilibrium(rho, ux, uy), atol=1e-16)
        for actual, expected in zip(solver.macroscopic(F), (rho, ux, uy)):
            np.testing.assert_allclose(actual, expected, atol=1e-16)

    def test_boundary_reconstruction_moments(self):
        rho = np.array([1.0, 1.01, .99])
        F = np.broadcast_to(solver.weights, (3, 2, 9)).copy()
        solver.set_boundary(F, (slice(None), 0), (slice(None), 1),
                            rho, np.full(3, .03), np.full(3, .01))
        for actual, expected in zip(solver.macroscopic(F[:, 0]), (rho, .03, .01)):
            np.testing.assert_allclose(actual, expected, atol=1e-16)

    @unittest.skipUnless(reference is not None, '需要同级参考求解器和 Numba')
    def test_reference_fields_forces_and_boundaries(self):
        # 单步、奇数步、不同网格/Re；最后一个采样间隔不足整段也要保存。
        for n, re, steps in ((8, 50., 1), (8, 100., 7), (16, 80., 201), (32, 100., 160)):
            with self.subTest(N=n, Re=re, steps=steps), tempfile.TemporaryDirectory(dir=BASE) as tmp:
                end = steps*.03/n
                with patch.multiple(config, N=n, Re=re, U=.03, t_end=end,
                                    Lx_D=10., Ly_D=2.5,
                                    sample_dt=.05, OUTPUT=Path(tmp)/'run',
                                    SAVE_GIF=(steps == 7), GIF_DT=.0075, GIF_FPS=15):
                    with contextlib.redirect_stdout(io.StringIO()):
                        F, history, out = simple.main()
                cfg = reference.Config(resolution=n, re=re, t_end=end, stats_start=0)
                geom = reference.geometry(n)
                nx, ny, solid, fluid, interior, off, lp, lk, lq = geom
                old = reference.initial_state(cfg, geom)
                post, buf = old.copy(), old.copy()
                step = 0
                for row in history[1:]:
                    count = int(row[0])-step
                    old, buf, fx, fy = reference.advance(old, post, buf, count,
                        cfg.tau, cfg.u_lattice, nx, ny, fluid, interior, off, lp, lk, lq)
                    expected = [fx/(.5*.03**2*n), fy/(.5*.03**2*n), *reference.diagnostics(old, geom)]
                    np.testing.assert_allclose(row[2:], expected, atol=2e-11, rtol=2e-11)
                    step = int(row[0])
                np.testing.assert_allclose(F.reshape(-1, 9), old, atol=2e-13, rtol=2e-12)
                # 对照全场已覆盖开放上下边界、入口和密度/速度对流出口。
                self.assertTrue((out/'flow.png').is_file())
                self.assertTrue((out/'coefficients.png').is_file())
                for suffix in ('png', 'csv', 'json'):
                    self.assertTrue((out/f'force_statistics.{suffix}').is_file())
                np.testing.assert_array_equal(np.load(out/'final_state.npz')['F'], F)
                np.testing.assert_allclose(np.loadtxt(out/'history.csv', delimiter=',', skiprows=1), history)
                if steps == 7:
                    with np.load(out/'animation_frames.npz') as snapshots:
                        np.testing.assert_array_equal(snapshots['steps'], [0, 2, 4, 6, 7])
                        self.assertEqual(snapshots['fields'].shape, (5, 2, ny, nx))
                    with Image.open(out/'flow.gif') as gif:
                        self.assertEqual(gif.n_frames, 5)
                        self.assertEqual(gif.info['loop'], 0)
                        for frame in range(gif.n_frames):
                            gif.seek(frame)
                            gif.load()

    def test_custom_domain_grid_and_boundaries(self):
        params = dict(N=8, Re=50., U=.03, t_end=.015,
                      sample_dt=.005, perturbation=.001)
        for lx, ly, shape in ((12., 4., (33, 97, 9)),
                              (10., 5., (41, 81, 9)),
                              (8.07, 3.07, (26, 66, 9)),
                              (3., 1.5, (13, 25, 9))):
            with self.subTest(Lx_D=lx, Ly_D=ly):
                F, history, solid = solver.solve(**params, Lx_D=lx, Ly_D=ly)
                self.assertEqual(F.shape, shape)
                self.assertTrue(np.isfinite(F).all())
                self.assertTrue(np.isfinite(history).all())
                yy, xx = np.mgrid[:shape[0], :shape[1]]
                xc, yc = (shape[1]-1)/4, (shape[0]-1)/2
                np.testing.assert_array_equal(solid, (xx-xc)**2+(yy-yc)**2 <= 4**2)
                _, ux, uy = solver.macroscopic(F[:, 0])
                np.testing.assert_allclose(ux, .03, atol=1e-15)
                np.testing.assert_allclose(uy, 0., atol=1e-15)

    def test_config_domain_output_and_plot_extent(self):
        extents = []
        centers = []
        original_imshow = Axes.imshow
        original_add_patch = Axes.add_patch

        def record_extent(ax, *args, **kwargs):
            extents.append(kwargs['extent'])
            return original_imshow(ax, *args, **kwargs)

        def record_center(ax, artist):
            if hasattr(artist, 'center'):
                centers.append(artist.center)
            return original_add_patch(ax, artist)

        with tempfile.TemporaryDirectory(dir=BASE) as tmp:
            with patch.multiple(config, N=8, Lx_D=12., Ly_D=4., Re=50., U=.03,
                                t_end=.0075, sample_dt=.005, OUTPUT=Path(tmp)/'run',
                                SAVE_GIF=True, GIF_DT=.0075, GIF_FPS=15), \
                    patch.object(Axes, 'imshow', record_extent), \
                    patch.object(Axes, 'add_patch', record_center):
                F, _, out = simple.main()
            self.assertEqual(F.shape, (33, 97, 9))
            self.assertEqual(extents, [(0, 480., 0, 160.)]*4)
            self.assertEqual(centers, [(120., 80.)]*4)
            with np.load(out/'final_state.npz') as data:
                self.assertEqual(data['Lx_D'], 12.)
                self.assertEqual(data['Ly_D'], 4.)
                self.assertEqual(data['center_x_D'], 3.)
                self.assertEqual(data['center_y_D'], 2.)
            with np.load(out/'fields.npz') as data:
                self.assertEqual(data['x_mm'][-1], 480.)
                self.assertEqual(data['y_mm'][-1], 160.)
            with np.load(out/'animation_frames.npz') as data:
                self.assertEqual(data['fields'].shape, (2, 2, 33, 97))
                self.assertEqual(data['center_x_D'], 3.)
                self.assertEqual(data['center_y_D'], 2.)
            with Image.open(out/'flow.gif') as gif:
                self.assertEqual(gif.n_frames, 2)

    def test_invalid_domain(self):
        params = dict(N=8, Re=50., U=.03, t_end=.01,
                      sample_dt=.005, perturbation=.001)
        for key, value in (('Lx_D', 0), ('Ly_D', -1), ('Lx_D', np.nan),
                           ('Ly_D', np.inf), ('Lx_D', 2.875), ('Ly_D', 1.375)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                solver.solve(**params, **{key: value})

    def test_invalid_parameter_and_refuse_overwrite(self):
        params = dict(N=16, Re=100., U=.03, t_end=1., sample_dt=.05, perturbation=.001)
        with self.assertRaises(ValueError):
            solver.solve(**(params | dict(N=15)))
        with self.assertRaises(ValueError):
            solver.solve(**(params | dict(t_end=0)))
        with tempfile.TemporaryDirectory(dir=BASE) as tmp:
            with patch.object(config, 'OUTPUT', tmp), self.assertRaises(FileExistsError):
                simple.main()


if __name__ == '__main__':
    unittest.main()
