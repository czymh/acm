"""Numerical checks for projected mass profiles."""

# ruff: noqa: INP001
import numpy as np
import pytest

from acm.estimators.weak_lensing import DeltaSigma

pytest.importorskip("Corrfunc")


@pytest.mark.parametrize("los", ["x", "y", "z"])
def test_periodic_pairs(los: str) -> None:
    """Compare with a direct minimum-image sum and exact annular integral."""
    box, depth, mass = 32.0, 2.25, 2.5e12
    galaxies = np.array([[0.25, 0.25, 0.25], [14, 14, 14]], dtype="f4")
    particles = np.array(
        [
            [31.75, 0.25, 0.25],
            [1.625, 0.375, 0.75],
            [31, 30.5, 31.25],
            [15.75, 15.5, 14.5],
            [14, 13.875, 17.5],
            [17, 17.75, 14.25],
            [17.25, 14.25, 15.5],
        ],
        dtype="f4",
    )
    edges = np.array([1.0, 2.25, 5.0, 7.0])
    lo, hi = edges[:-1], edges[1:]
    axis = "xyz".index(los)
    offsets = particles.astype(float) - galaxies[:, None, :]
    offsets -= box * np.rint(offsets / box)
    pairs = offsets[np.abs(offsets[..., axis]) < depth]
    r = np.linalg.norm(np.delete(pairs, axis, axis=1), axis=1)[:, None]

    weight = mass * 1e-12 / (len(galaxies) * np.pi * (hi**2 - lo**2))
    sigma = weight * ((lo <= r) & (r < hi)).sum(axis=0)
    background = 2 * depth * len(particles) * mass * 1e-12 / box**3
    exact = weight * (2 * np.log(hi / np.clip(r, lo, hi))).sum(axis=0) - sigma

    estimator = DeltaSigma(particles, mass, box)
    result = estimator.compute(galaxies, edges, pimax=depth, los=los)
    np.testing.assert_array_equal(result.edges, edges)
    np.testing.assert_allclose(result.rp, (lo + hi) / 2)
    np.testing.assert_allclose(result.sigma, sigma)
    np.testing.assert_allclose(result.sigma_excess, sigma - background)
    threaded = estimator.compute(
        galaxies, edges, pimax=depth, los=los, nsub=10, nthreads=2
    )
    np.testing.assert_array_equal(result.delta_sigma, threaded.delta_sigma)
    fine = estimator.compute(galaxies, edges, pimax=depth, los=los, nsub=160)
    for profile, nsub in [(result, 10), (fine, 160)]:
        # The log kernel can vary by at most twice the fine-bin log width.
        bound = 2 * np.log(hi / lo) * sigma / nsub
        np.testing.assert_array_less(np.abs(profile.delta_sigma - exact), bound + 1e-13)


def test_uniform_sheet() -> None:
    """Equal mass per area in the aperture and both rings gives zero contrast."""
    particles = np.zeros((16, 3), dtype="f4")
    particles[1:4, 0] = 1.5
    particles[4:, 0] = 3.0
    result = DeltaSigma(particles, 1e12, 32.0).compute(
        np.zeros((1, 3), dtype="f4"), np.array([1.0, 2.0, 4.0]), pimax=4.0, nsub=1
    )
    np.testing.assert_allclose(result.sigma, 1 / np.pi)
    np.testing.assert_allclose(result.delta_sigma, 0, atol=1e-14)
