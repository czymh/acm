"""Projected mass profiles in periodic simulation boxes."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DeltaSigmaResult:
    """Area-averaged comoving profiles in h Msun/pc^2 and radii in Mpc/h."""

    rp: np.ndarray
    edges: np.ndarray
    sigma: np.ndarray
    sigma_excess: np.ndarray
    delta_sigma: np.ndarray


def _coordinates(positions: np.ndarray, boxsize: float) -> np.ndarray:
    """Store each Cartesian coordinate contiguously for Corrfunc."""
    xyz = np.ascontiguousarray(np.asarray(positions).T, dtype=np.float32)
    if xyz.ndim != 2 or xyz.shape[0] != 3 or not xyz.shape[1]:
        raise ValueError("Expected nonempty positions of shape (N, 3).")
    if not (xyz.min() >= 0 and xyz.max() <= boxsize):
        raise ValueError("Positions must lie in the periodic box [0, boxsize].")
    return xyz


class DeltaSigma:
    """Stack projected mass around galaxies in a periodic cube.

    Parameters
    ----------
    particle_positions : array_like
        Comoving Cartesian positions of shape (N, 3) in Mpc/h, in [0, boxsize].
    particle_mass : float
        Effective mass per equal-mass particle in Msun/h, including any sampling
        correction. The background density is inferred from the supplied sample.
    boxsize : float
        Comoving side length in Mpc/h.
    """

    def __init__(
        self,
        particle_positions: np.ndarray,
        particle_mass: float,
        boxsize: float,
    ) -> None:
        if not (0 < particle_mass < np.inf and 0 < boxsize < np.inf):
            raise ValueError("Particle mass and box size must be finite and positive.")
        self._particles = _coordinates(particle_positions, boxsize)
        self.particle_mass = float(particle_mass)
        self.boxsize = float(boxsize)

    def compute(
        self,
        galaxy_positions: np.ndarray,
        edges: np.ndarray,
        pimax: float = 100.0,
        los: str = "z",
        nsub: int = 10,
        nthreads: int = 1,
    ) -> DeltaSigmaResult:
        """Measure area-averaged profiles using the cosmodesi Corrfunc backend.

        Parameters
        ----------
        galaxy_positions : array_like
            Comoving lens positions of shape (N, 3) in Mpc/h.
        edges : array_like
            Positive, increasing projected bin edges in Mpc/h. The mass inside
            the first edge contributes to all enclosed averages.
        pimax : float
            Half-depth of the projection cylinder in Mpc/h.
        los : str
            Line of sight, one of 'x', 'y' or 'z'.
        nsub : int
            Logarithmic subdivisions per annulus. Surface density is treated
            as constant within each subdivision for the enclosed-mass integral.
        nthreads : int
            Number of Corrfunc threads.

        Returns
        -------
        DeltaSigmaResult
            Total, background-subtracted and differential surface densities
            (mean interior minus local) in comoving h Msun/pc^2. The reported
            radii are arithmetic bin midpoints, in Mpc/h.
        """
        from Corrfunc.theory import DDrppi  # noqa: PLC0415

        edges = np.asarray(edges, dtype=np.float64)
        if (
            edges.ndim != 1
            or edges.size < 2
            or not edges[0] > 0
            or not np.all(np.diff(edges) > 0)
            or not edges[-1] <= self.boxsize / 2
        ):
            raise ValueError("Require 0 < edges[0] < ... < edges[-1] <= boxsize/2.")
        if not 0 < pimax <= self.boxsize / 2:
            raise ValueError("Require 0 < pimax <= boxsize/2.")
        if nsub < 1 or nthreads < 1:
            raise ValueError("nsub and nthreads must be positive.")
        if los not in ("x", "y", "z"):
            raise ValueError("los must be 'x', 'y' or 'z'.")

        galaxies = _coordinates(galaxy_positions, self.boxsize)
        i, j, k = {"x": (1, 2, 0), "y": (2, 0, 1), "z": (0, 1, 2)}[los]
        grid = np.geomspace(edges[:-1], edges[1:], nsub + 1, axis=1)
        fine = np.r_[grid[:, :-1].ravel(), edges[-1]]
        pairs = DDrppi(
            autocorr=0,
            nthreads=nthreads,
            binfile=np.r_[0.0, fine],
            pimax=pimax,
            npibins=1,
            X1=galaxies[i],
            Y1=galaxies[j],
            Z1=galaxies[k],
            X2=self._particles[i],
            Y2=self._particles[j],
            Z2=self._particles[k],
            periodic=True,
            boxsize=self.boxsize,
            output_rpavg=False,
            copy_particles=True,
        )
        counts = pairs["npairs"]
        mass_per_pair = self.particle_mass / galaxies.shape[1]
        interior = np.cumsum(counts[:-1], dtype=np.float64) * mass_per_pair
        area = np.pi * np.diff(fine**2)
        mass = counts[1:] * mass_per_pair
        # Integrate 2 pi R [mean Sigma(<R) - Sigma(R)] across each subannulus.
        delta_mass = (
            2
            * np.diff(np.log(fine))
            * (interior - np.pi * fine[:-1] ** 2 * mass / area)
        )
        conversion = 1e-12 / (np.pi * np.diff(edges**2))
        sigma = mass.reshape(-1, nsub).sum(axis=1) * conversion
        rho = self._particles.shape[1] * self.particle_mass / self.boxsize**3
        return DeltaSigmaResult(
            rp=(edges[:-1] + edges[1:]) / 2,
            edges=edges,
            sigma=sigma,
            sigma_excess=sigma - 2 * pimax * rho * 1e-12,
            delta_sigma=delta_mass.reshape(-1, nsub).sum(axis=1) * conversion,
        )
