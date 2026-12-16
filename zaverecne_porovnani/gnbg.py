"""
Načtení instancí GNBG benchmarku (Generalized Numerical Benchmark Generator) a jejich
vektorové vyhodnocení.

Parametry instancí jsou v souborech gnbg/f*.mat převzatých z
https://github.com/TBU-AILab/LLMdesignedEA-comp/tree/main/codes/GNBG-Python
(původní autor: D. Yazdani, licence GPL – viz gnbg/LICENSE).

Reference:
  D. Yazdani, M. N. Omidvar, D. Yazdani, K. Deb, A. H. Gandomi, "GNBG: A Generalized and
  Configurable Benchmark Generator for Continuous Numerical Optimization," arXiv:2312.07083, 2023.
  A. H. Gandomi, D. Yazdani, M. N. Omidvar, K. Deb, "GNBG-Generated Test Suite for Box-Constrained
  Numerical Global Optimization," arXiv:2312.07034, 2023.

Původní implementace (GNBG.fitness) počítá každé řešení zvlášť ve smyčce, což je při
stovkách milionů ohodnocení příliš pomalé. Tady je stejný vzorec přepsaný maticově:

    f(x) = min_k { sigma_k + ( T_k(R_k (x - m_k))^T  H_k  T_k(R_k (x - m_k)) )^lambda_k }

    T(y) = exp(log(y)  + mu_1 (sin(w_1 log(y))  + sin(w_2 log(y))))    pro y > 0
    T(y) = -exp(log(-y) + mu_2 (sin(w_3 log(-y)) + sin(w_4 log(-y))))   pro y < 0
    T(0) = 0

H_k je diagonální, takže kvadratická forma je jen sum_j H_kj * T_j^2.
Funkce `self_test()` kontroluje maticový výpočet proti stejnému vzorci počítanému po jednom řešení.
"""

import os
from dataclasses import dataclass

import numpy as np

GNBG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gnbg')


def _transform(Y: np.ndarray, mu: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Nelineární transformace T (vytváří nepravidelnosti / lokální optima)."""
    out = np.zeros_like(Y)
    pos, neg = Y > 0, Y < 0
    with np.errstate(divide='ignore'):
        lp = np.log(Y[pos])
        ln = np.log(-Y[neg])
    out[pos] = np.exp(lp + mu[0] * (np.sin(omega[0] * lp) + np.sin(omega[1] * lp)))
    out[neg] = -np.exp(ln + mu[1] * (np.sin(omega[2] * ln) + np.sin(omega[3] * ln)))
    return out


@dataclass
class GNBGInstance:
    """Jedna instance GNBG. Rozhraní (name, func, lower, upper) odpovídá třídě Problem z předchozích úkolů."""
    index: int
    dimension: int
    max_evals: int
    threshold: float
    lower: float
    upper: float
    optimum_value: float
    optimum_position: np.ndarray
    comp_min_pos: np.ndarray    # (o, D)
    comp_sigma: np.ndarray      # (o,)
    comp_h: np.ndarray          # (o, D)
    mu: np.ndarray              # (o, 2)
    omega: np.ndarray           # (o, 4)
    lam: np.ndarray             # (o,)
    rotation: np.ndarray        # (o, D, D)

    @property
    def name(self) -> str:
        return f'f{self.index}'

    def func(self, X: np.ndarray) -> np.ndarray:
        """Vektorové ohodnocení: X má tvar (n, D), výsledek (n,)."""
        X = np.atleast_2d(X)
        best = np.full(X.shape[0], np.inf)
        for k in range(len(self.comp_sigma)):
            Z = (X - self.comp_min_pos[k]) @ self.rotation[k].T      # R (x - m) pro všechny řádky
            T = _transform(Z, self.mu[k], self.omega[k])
            val = self.comp_sigma[k] + (T ** 2 @ self.comp_h[k]) ** self.lam[k]
            best = np.minimum(best, val)
        return best


def load_instance(index: int) -> GNBGInstance:
    from scipy.io import loadmat

    g = loadmat(os.path.join(GNBG_DIR, f'f{index}.mat'))['GNBG']
    get = lambda key: np.array(g[key][0, 0])
    scalar = lambda key: get(key).item()

    o = int(scalar('o'))
    D = int(scalar('Dimension'))
    R = get('RotationMatrix').astype(np.float64)
    R = np.repeat(R[None], o, axis=0) if R.ndim == 2 else np.moveaxis(R, 2, 0)

    return GNBGInstance(
        index=index,
        dimension=D,
        max_evals=int(scalar('MaxEvals')),
        threshold=float(scalar('AcceptanceThreshold')),
        lower=float(scalar('MinCoordinate')),
        upper=float(scalar('MaxCoordinate')),
        optimum_value=float(scalar('OptimumValue')),
        optimum_position=get('OptimumPosition').astype(np.float64).ravel(),
        comp_min_pos=get('Component_MinimumPosition').astype(np.float64).reshape(o, D),
        comp_sigma=get('ComponentSigma').astype(np.float64).ravel(),
        comp_h=get('Component_H').astype(np.float64).reshape(o, D),
        mu=get('Mu').astype(np.float64).reshape(o, 2),
        omega=get('Omega').astype(np.float64).reshape(o, 4),
        lam=get('lambda').astype(np.float64).ravel(),
        rotation=R,
    )


def _reference_fitness(inst: GNBGInstance, x: np.ndarray) -> float:
    """Přímý přepis původní smyčky z GNBG_instances.py (pro jedno řešení) – jen pro kontrolu."""
    x = x.reshape(-1, 1)
    f = []
    for k in range(len(inst.comp_sigma)):
        R = inst.rotation[k]
        d = x - inst.comp_min_pos[k].reshape(-1, 1)
        a = _transform((d.T @ R.T), inst.mu[k], inst.omega[k])
        b = _transform(R @ d, inst.mu[k], inst.omega[k])
        f.append((inst.comp_sigma[k] + (a @ np.diag(inst.comp_h[k]) @ b) ** inst.lam[k])[0, 0])
    return min(f)


def self_test(indices=(6, 11, 14)):
    rng = np.random.default_rng(0)
    for i in indices:
        inst = load_instance(i)
        X = rng.uniform(inst.lower, inst.upper, size=(20, inst.dimension))
        fast = inst.func(X)
        ref = np.array([_reference_fitness(inst, x) for x in X])
        f_opt = inst.func(inst.optimum_position[None])[0]
        print(f'{inst.name}: D={inst.dimension}, o={len(inst.comp_sigma)}, max_rel_diff='
              f'{np.max(np.abs(fast - ref) / np.abs(ref)):.2e}, '
              f'f(x*)-f*={f_opt - inst.optimum_value:.2e}')


if __name__ == '__main__':
    self_test()
