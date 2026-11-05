import os
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. DEFINICE ÚČELOVÝCH FUNKCÍ (PROBLEM DEFINITIONS)
# ==========================================
# Všechny funkce jsou minimalizační a pracují vektorově nad celým hejnem:
# vstup X má tvar (počet_částic, dimenze), výstup tvar (počet_částic,).

def sphere(X: np.ndarray) -> np.ndarray:
    """
    Sphere (De Jong 1): f(x) = sum(x_i^2)
    Unimodální, separabilní. Globální minimum f(0, ..., 0) = 0.
    """
    return np.sum(X ** 2, axis=1)


def rosenbrock(X: np.ndarray) -> np.ndarray:
    """
    Rosenbrock (De Jong 2): f(x) = sum(100 * (x_{i+1} - x_i^2)^2 + (1 - x_i)^2)
    Nonseparabilní, minimum leží v úzkém zakřiveném "údolí". Minimum f(1, ..., 1) = 0.
    """
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1.0 - X[:, :-1]) ** 2, axis=1)


def schwefel(X: np.ndarray) -> np.ndarray:
    """
    Schwefel: f(x) = 418.9829 * D - sum(x_i * sin(sqrt(|x_i|)))
    Silně multimodální, separabilní, globální minimum je daleko od druhého nejlepšího lokálního.
    Minimum f(420.9687, ..., 420.9687) ≈ 0.
    """
    D = X.shape[1]
    return 418.9829 * D - np.sum(X * np.sin(np.sqrt(np.abs(X))), axis=1)


@dataclass
class Problem:
    name: str
    func: Callable[[np.ndarray], np.ndarray]
    lower: float
    upper: float


PROBLEMS = [
    Problem('Sphere', sphere, -5.12, 5.12),
    Problem('Rosenbrock', rosenbrock, -2.048, 2.048),
    Problem('Schwefel', schwefel, -500.0, 500.0),
]


# ==========================================
# 2. TOPOLOGIE (VÝBĚR gBest PRO KAŽDOU ČÁSTICI)
# ==========================================
# Topologie vrací pro každou částici index nejlepšího pBestu, od kterého přejímá informaci.

def global_topology(pbest_fit: np.ndarray) -> np.ndarray:
    """Globální topologie (hvězda): všechny částice přejímají gBest od celého hejna."""
    return np.full(len(pbest_fit), np.argmin(pbest_fit))


def ring_topology(neighborhood: int) -> Callable[[np.ndarray], np.ndarray]:
    """
    Kruhová topologie s velikostí sousedství N: částice i přejímá informaci od N částic "vlevo"
    a N "vpravo" podle ID (např. ID 40, N = 2 -> 38, 39, 41, 42) a od sebe samé.
    Indexy jsou modulo NP, takže první a poslední částice jsou sousedé (kruh).
    """
    def topology(pbest_fit: np.ndarray) -> np.ndarray:
        n = len(pbest_fit)
        offsets = np.arange(-neighborhood, neighborhood + 1)
        neighbors = (np.arange(n)[:, None] + offsets) % n          # tvar (NP, 2N + 1)
        return neighbors[np.arange(n), np.argmin(pbest_fit[neighbors], axis=1)]
    return topology


# ==========================================
# 3. HLAVNÍ TŘÍDA PSO
# ==========================================

class ParticleSwarmOptimization:
    """
    PSO se setrvačností:
        v(i+1) = w * v(i) + c1 * Rand * (pBest - x(i)) + c2 * Rand * (gBest - x(i))
        x(i+1) = x(i) + v(i+1)
    Setrvačnost je buď konstantní, nebo lineárně klesá: w = w_start - (w_start - w_end) * i / n.
    Platí v(0) = 0 a v_max = 0.2 * Range.
    """

    def __init__(
        self,
        problem: Problem,
        topology: Callable[[np.ndarray], np.ndarray] = global_topology,
        dimension: int = 10,
        pop_size: int = 50,
        w_start: float = 0.7,
        w_end: float = 0.7,
        c1: float = 1.49618,
        c2: float = 1.49618,
        max_evaluations: int = 10000,
        seed: int = None,
    ):
        self.problem = problem
        self.topology = topology
        self.dimension = dimension
        self.pop_size = pop_size
        self.w_start, self.w_end = w_start, w_end
        self.c1, self.c2 = c1, c2
        self.max_evaluations = max_evaluations
        self.v_max = 0.2 * (problem.upper - problem.lower)
        self.rng = np.random.default_rng(seed)

    def handle_bounds(self, X: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Ošetření (za)hraničních stavů: souřadnice, která vyletěla z prohledávaného prostoru,
        se vrátí na hranici a příslušná složka rychlosti se vynuluje (částice "narazí do zdi").
        """
        outside = (X < self.problem.lower) | (X > self.problem.upper)
        return np.clip(X, self.problem.lower, self.problem.upper), np.where(outside, 0.0, V)

    def run(self) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Spustí PSO a sleduje nejlepší dosaženou hodnotu účelové funkce po každém ohodnocení.

        :return: (historie best-so-far délky max_evaluations, nejlepší hodnota, nejlepší řešení)
        """
        rng = self.rng
        NP, D = self.pop_size, self.dimension
        history = np.empty(self.max_evaluations)

        # Inicializace: náhodné pozice v prohledávaném prostoru, v(0) = 0
        X = rng.uniform(self.problem.lower, self.problem.upper, size=(NP, D))
        V = np.zeros((NP, D))
        fitnesses = self.problem.func(X)
        evals = NP
        history[:evals] = np.minimum.accumulate(fitnesses)

        pbest, pbest_fit = X.copy(), fitnesses.copy()

        # Počet iterací n pro lineární pokles setrvačnosti (MAXFES je ukončovací podmínka)
        n_iterations = int(np.ceil((self.max_evaluations - NP) / NP))
        i = 0

        while evals < self.max_evaluations:
            w = self.w_start - (self.w_start - self.w_end) * i / n_iterations

            # gBest pro každou částici podle topologie (u globální je pro všechny stejný)
            gbest = pbest[self.topology(pbest_fit)]

            # Rand je pro každou složku vektoru nové náhodné číslo z U(0, 1)
            r1, r2 = rng.random((NP, D)), rng.random((NP, D))
            V = w * V + self.c1 * r1 * (pbest - X) + self.c2 * r2 * (gbest - X)
            V = np.clip(V, -self.v_max, self.v_max)
            X = X + V
            X, V = self.handle_bounds(X, V)

            # Poslední iterace se ohodnotí jen částečně, aby nebyl překročen rozpočet MAXFES
            m = min(NP, self.max_evaluations - evals)
            f_X = self.problem.func(X[:m])
            history[evals:evals + m] = np.minimum(history[evals - 1], np.minimum.accumulate(f_X))
            evals += m

            # Aktualizace osobních nejlepších pozic
            improved = f_X < pbest_fit[:m]
            pbest[:m][improved] = X[:m][improved]
            pbest_fit[:m][improved] = f_X[improved]
            i += 1

        best_idx = int(np.argmin(pbest_fit))
        return history, float(pbest_fit[best_idx]), pbest[best_idx].copy()


# ==========================================
# 4. KONFIGURACE VARIANT
# ==========================================

DIMENSION = 10
MAX_EVALS = 10000 * DIMENSION   # MAXFES podle CEC benchmarků
RUNS = 30
POP_SIZE = 50                   # NP v rozsahu 20-100

# Varianty ze zadání
VARIANTS = {
    'PSO w=0.8->0.3, global': dict(w_start=0.8, w_end=0.3, c1=2.0, c2=2.0, topology=global_topology),
    'PSO w=0.7, global': dict(w_start=0.7, w_end=0.7, c1=1.49618, c2=1.49618, topology=global_topology),
    'PSO w=0.7, ring N=3': dict(w_start=0.7, w_end=0.7, c1=1.49618, c2=1.49618, topology=ring_topology(3)),
}


def run_many(problem: Problem, params: dict, runs: int = RUNS) -> Tuple[np.ndarray, np.ndarray]:
    """Provede `runs` nezávislých běhů. Vrací matici historií a pole finálních výsledků."""
    histories = np.empty((runs, MAX_EVALS))
    finals = np.empty(runs)
    for r in range(runs):
        pso = ParticleSwarmOptimization(problem, dimension=DIMENSION, pop_size=POP_SIZE,
                                        max_evaluations=MAX_EVALS, seed=r, **params)
        histories[r], finals[r], _ = pso.run()
    return histories, finals


def stats(values: np.ndarray) -> Dict[str, float]:
    return {
        'best': np.min(values), 'worst': np.max(values), 'mean': np.mean(values),
        'median': np.median(values), 'std': np.std(values),
    }


# ==========================================
# 5. HLAVNÍ EXPERIMENT A VIZUALIZACE
# ==========================================

def run_experiment_suite(results_dir: str):
    """
    Pro každou funkci (Sphere, Rosenbrock, Schwefel) a každou variantu PSO provede 30 běhů
    v 10D, vykreslí průměrné konvergenční křivky, boxploty a uloží statistiky
    (best / worst / mean / median / std).
    """
    print('=' * 82)
    print(f' PSO | D={DIMENSION}, MAXFES={MAX_EVALS}, {RUNS} běhů, NP={POP_SIZE}')
    print('=' * 82)

    lines = []
    all_finals = {}

    for problem in PROBLEMS:
        header = f'{"Varianta":<24}{"Best":>12}{"Worst":>12}{"Mean":>12}{"Median":>12}{"Std":>12}'
        block = [f'\n--- {problem.name} [{problem.lower}, {problem.upper}]^{DIMENSION} ---', header, '-' * len(header)]

        plt.figure(figsize=(10, 6))
        finals_per_variant = {}
        for name, params in VARIANTS.items():
            histories, finals = run_many(problem, params)
            finals_per_variant[name] = finals
            s = stats(finals)
            block.append(f'{name:<24}{s["best"]:>12.4g}{s["worst"]:>12.4g}{s["mean"]:>12.4g}'
                         f'{s["median"]:>12.4g}{s["std"]:>12.4g}')
            plt.plot(np.arange(1, MAX_EVALS + 1), histories.mean(axis=0), label=name, linewidth=2)

        all_finals[problem.name] = finals_per_variant
        for line in block:
            print(line)
        lines.extend(block)

        plt.yscale('log')
        plt.title(f'Průměrná konvergence PSO: {problem.name} (D={DIMENSION}, {RUNS} běhů)')
        plt.xlabel('Počet ohodnocení účelové funkce')
        plt.ylabel('Nejlepší nalezená hodnota f(x) (log)')
        plt.grid(True, which='both', linestyle=':', alpha=0.6)
        plt.legend()
        filename = os.path.join(results_dir, f'{problem.name.lower()}_convergence.png')
        plt.savefig(filename, dpi=200, bbox_inches='tight')
        plt.close()
        print(f'  [+] Graf uložen do: {filename}')

    # Boxploty finálních výsledků všech variant
    fig, axes = plt.subplots(1, len(PROBLEMS), figsize=(18, 6))
    for ax, problem in zip(axes, PROBLEMS):
        data = all_finals[problem.name]
        ax.boxplot(list(data.values()), tick_labels=[name.replace(', ', '\n') for name in data])
        ax.set_yscale('log')
        ax.set_title(f'{problem.name} – finální hodnoty ({RUNS} běhů)')
        ax.grid(True, which='both', linestyle=':', alpha=0.6)
        ax.tick_params(axis='x', labelsize=9)
    filename = os.path.join(results_dir, 'boxplot_final.png')
    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'\n[+] Boxploty uloženy do: {filename}')

    path = os.path.join(results_dir, 'statistiky.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'D={DIMENSION}, MAXFES={MAX_EVALS}, {RUNS} běhů, NP={POP_SIZE}, v_max=0.2*Range, v(0)=0\n')
        f.write('1) w=0.8->0.3 lineárně, c1=c2=2, globální | 2) w=0.7, c1=c2=1.49618, globální | '
                '3) w=0.7, c1=c2=1.49618, kruhová N=3\n')
        f.write('\n'.join(lines) + '\n')
    print(f'[+] Statistiky uloženy do: {path}')


if __name__ == '__main__':
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    run_experiment_suite(results_dir)

# Při práci jsem využil Claude Opus 5.5.
# AI jsem využil ke stěžejním částem: implementace PSO (všechny 3 varianty, kruhovou topologii, ošetření hranic) a příprava grafů.
# Testovací funkce, nastavení a spuštění experimentu a struktura skriptu vychází z mého úkolu z DE.
