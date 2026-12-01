import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. DEFINICE ÚČELOVÝCH FUNKCÍ (PROBLEM DEFINITIONS)
# ==========================================
# Všechny funkce jsou minimalizační a pracují vektorově:
# vstup X má tvar (počet_bodů, dimenze), výstup tvar (počet_bodů,).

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


class BudgetExhausted(Exception):
    """Vyhodí se, když je vyčerpán rozpočet MAXFES (ukončení uprostřed migrace)."""


# ==========================================
# 2. HLAVNÍ TŘÍDA SOMA
# ==========================================

class SOMA:
    """
    Self-Organizing Migrating Algorithm (Zelinka).

    Migrace jedince i k Leaderovi L (pro t = Step, 2*Step, ..., <= PathLength):
        x_ij(t) = x_ij,start + (x_Lj - x_ij,start) * t * PRTVector_j
    PRTVector_j = 1, pokud rnd_j < PRT, jinak 0 – generuje se znovu pro každý krok t
    (podle pseudokódu z přednášky je uvnitř cyklu "While t <= PathLength").
    Jedinec se po migraci přesune na nejlepší pozici na své cestě, pokud je tato pozice
    alespoň tak dobrá jako start (f(x) <= f(x_start)), jinak zůstává na místě.

    Strategie:
      - 'all_to_random' (ATR): na začátku každé migrace se náhodně vybere jeden Leader,
                               k němu migrují všichni ostatní.
      - 'all_to_best'   (ATB, = All-To-One): Leader je jedinec s nejlepší hodnotou f.
      - 'all_to_all'    (ATA): každý jedinec migruje ke všem ostatním, po každé cestě se vrací
                               na svou původní pozici a pamatuje si nejlepší nalezenou pozici.
                               Populace se aktualizuje až poté, co všichni dokončí své migrace.
    """

    STRATEGIES = ('all_to_random', 'all_to_best', 'all_to_all')

    def __init__(
        self,
        problem: Problem,
        strategy: str = 'all_to_best',
        dimension: int = 10,
        pop_size: int = 30,
        path_length: float = 3.0,
        step: float = 0.11,
        prt: float = 0.3,
        min_div: Optional[float] = None,
        max_evaluations: int = 10000,
        seed: int = None,
    ):
        if strategy not in self.STRATEGIES:
            raise ValueError(f'Neznámá strategie: {strategy}')
        self.problem = problem
        self.strategy = strategy
        self.dimension = dimension
        self.pop_size = pop_size
        self.path_length = path_length
        self.step = step
        self.prt = prt
        self.min_div = min_div
        self.max_evaluations = max_evaluations
        self.rng = np.random.default_rng(seed)
        # Kroky t = Step, 2*Step, ..., <= PathLength (t = 0 je startovní pozice, tu už známe)
        self.ts = np.arange(1, int(np.floor(path_length / step + 1e-9)) + 1) * step

    # ---------- pomocné metody ----------

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """
        Ohodnotí body X a zapíše best-so-far do historie. Pokud by byl překročen MAXFES,
        ohodnotí se jen zbývající body a vyhodí se BudgetExhausted.
        """
        m = min(len(X), self.max_evaluations - self.evals)
        f = self.problem.func(X[:m])
        prev = self.history[self.evals - 1] if self.evals > 0 else np.inf
        self.history[self.evals:self.evals + m] = np.minimum(prev, np.minimum.accumulate(f))
        self.evals += m
        if m > 0 and f.min() < self.best_fit:
            k = int(np.argmin(f))
            self.best_fit, self.best_x = float(f[k]), X[k].copy()
        if m < len(X):
            raise BudgetExhausted
        return f

    def handle_bounds(self, P: np.ndarray) -> np.ndarray:
        """
        Ošetření hranic: souřadnice mimo prohledávaný prostor se nahradí náhodnou hodnotou
        z rozsahu [lower, upper] (klasický přístup u SOMA).
        """
        outside = (P < self.problem.lower) | (P > self.problem.upper)
        if outside.any():
            P = P.copy()
            P[outside] = self.rng.uniform(self.problem.lower, self.problem.upper, size=outside.sum())
        return P

    def migrate(self, start: np.ndarray, leader: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Jedna cesta jedince ze `start` k `leader`. Vrací nejlepší pozici na cestě a její f
        (porovnání se startem dělá volající).
        """
        prt_vectors = (self.rng.random((len(self.ts), self.dimension)) < self.prt).astype(float)
        path = start + (leader - start) * self.ts[:, None] * prt_vectors
        path = self.handle_bounds(path)
        f = self.evaluate(path)
        k = int(np.argmin(f))
        return path[k], float(f[k])

    # ---------- hlavní cyklus ----------

    def run(self) -> Tuple[np.ndarray, float, np.ndarray]:
        """
        Spustí SOMA až do vyčerpání MAXFES (nebo do poklesu diverzity pod MinDiv).

        :return: (historie best-so-far délky max_evaluations, nejlepší hodnota, nejlepší řešení)
        """
        NP, D = self.pop_size, self.dimension
        lo, hi = self.problem.lower, self.problem.upper
        self.history = np.empty(self.max_evaluations)
        self.evals = 0
        self.best_fit, self.best_x = np.inf, None

        try:
            # Inicializace: x_ij = x_j^(lo) + rand_j[0, 1] * (x_j^(hi) - x_j^(lo))
            pop = lo + self.rng.random((NP, D)) * (hi - lo)
            fit = self.evaluate(pop)

            while self.evals < self.max_evaluations:
                # MinDiv: rozdíl nejhoršího a nejlepšího jedince (volitelná ukončovací podmínka)
                if self.min_div is not None and fit.max() - fit.min() < self.min_div:
                    break

                new_pop, new_fit = pop.copy(), fit.copy()

                if self.strategy == 'all_to_all':
                    for i in range(NP):
                        for L in range(NP):
                            if L == i:
                                continue
                            # Každá cesta začíná z původní pozice i, Leader je z původní populace
                            x, f = self.migrate(pop[i], pop[L])
                            if f <= new_fit[i]:
                                new_pop[i], new_fit[i] = x, f
                else:
                    if self.strategy == 'all_to_best':
                        L = int(np.argmin(fit))
                    else:  # all_to_random
                        L = int(self.rng.integers(NP))
                    for i in range(NP):
                        if i == L:
                            continue  # Leader v této migraci nemigruje
                        x, f = self.migrate(pop[i], pop[L])
                        if f <= fit[i]:
                            new_pop[i], new_fit[i] = x, f

                pop, fit = new_pop, new_fit
        except BudgetExhausted:
            pass

        # Při předčasném ukončení (MinDiv) se zbytek historie doplní poslední hodnotou
        self.history[self.evals:] = self.history[self.evals - 1]
        return self.history, self.best_fit, self.best_x


# ==========================================
# 3. KONFIGURACE VARIANT
# ==========================================

DIMENSION = 10
MAX_EVALS = 10000 * DIMENSION   # MAXFES podle CEC benchmarků
RUNS = 30

# Doporučené hodnoty z přednášky: PathLength 2-3, Step 0.11 (nešlápnout přesně na Leadera),
# PRT 0.3, PopSize min. 25 pro ATO/ATR, nižší pro ATA (kvůli rozpočtu CFE).
COMMON = dict(path_length=3.0, step=0.11, prt=0.3)
VARIANTS = {
    'SOMA All-To-Random': dict(strategy='all_to_random', pop_size=30, **COMMON),
    'SOMA All-To-Best': dict(strategy='all_to_best', pop_size=30, **COMMON),
    'SOMA All-To-All': dict(strategy='all_to_all', pop_size=10, **COMMON),
}


def cfe_per_migration(params: dict) -> int:
    """
    Počet ohodnocení za jednu migraci (CFE z přednášky bez násobení počtem migrací):
      ATO/ATR: (PopSize - 1) * PathLength / Step
      ATA:     PopSize * (PopSize - 1) * PathLength / Step
    PathLength / Step je tu přesně počet kroků na cestě (floor).
    """
    steps = int(np.floor(params['path_length'] / params['step'] + 1e-9))
    NP = params['pop_size']
    return (NP * (NP - 1) if params['strategy'] == 'all_to_all' else NP - 1) * steps


def run_many(problem: Problem, params: dict, runs: int = RUNS) -> Tuple[np.ndarray, np.ndarray]:
    """Provede `runs` nezávislých běhů. Vrací matici historií a pole finálních výsledků."""
    histories = np.empty((runs, MAX_EVALS))
    finals = np.empty(runs)
    for r in range(runs):
        soma = SOMA(problem, dimension=DIMENSION, max_evaluations=MAX_EVALS, seed=r, **params)
        histories[r], finals[r], _ = soma.run()
    return histories, finals


def stats(values: np.ndarray) -> Dict[str, float]:
    return {
        'best': np.min(values), 'worst': np.max(values), 'mean': np.mean(values),
        'median': np.median(values), 'std': np.std(values),
    }


# ==========================================
# 4. HLAVNÍ EXPERIMENT A VIZUALIZACE
# ==========================================

def run_experiment_suite(results_dir: str):
    """
    Pro každou funkci (Sphere, Rosenbrock, Schwefel) a každou strategii SOMA provede 30 běhů
    v 10D, vykreslí průměrné konvergenční křivky, boxploty a uloží statistiky
    (best / worst / mean / median / std).
    """
    print('=' * 82)
    print(f' SOMA | D={DIMENSION}, MAXFES={MAX_EVALS}, {RUNS} běhů')
    for name, params in VARIANTS.items():
        per_mig = cfe_per_migration(params)
        print(f'  {name:<20} NP={params["pop_size"]:<3} CFE/migrace={per_mig:<5} '
              f'≈ {MAX_EVALS / per_mig:.1f} migrací')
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
        plt.title(f'Průměrná konvergence SOMA: {problem.name} (D={DIMENSION}, {RUNS} běhů)')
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
        ax.boxplot(list(data.values()), tick_labels=[name.replace('SOMA ', '') for name in data])
        ax.set_yscale('log')
        ax.set_title(f'{problem.name} – finální hodnoty ({RUNS} běhů)')
        ax.grid(True, which='both', linestyle=':', alpha=0.6)
    filename = os.path.join(results_dir, 'boxplot_final.png')
    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'\n[+] Boxploty uloženy do: {filename}')

    path = os.path.join(results_dir, 'statistiky.txt')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f'D={DIMENSION}, MAXFES={MAX_EVALS}, {RUNS} běhů, PathLength=3, Step=0.11, PRT=0.3\n')
        f.write(' | '.join(f'{name}: NP={p["pop_size"]}, CFE/migrace={cfe_per_migration(p)}'
                           for name, p in VARIANTS.items()) + '\n')
        f.write('\n'.join(lines) + '\n')
    print(f'[+] Statistiky uloženy do: {path}')


if __name__ == '__main__':
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)
    run_experiment_suite(results_dir)

# Při práci jsem využil Claude Opus 5.5.
# AI jsem využil ke stěžejním částem: implementace SOMA (strategie All-To-Random, All-To-Best,
# All-To-All, PRTVector, ošetření hranic), příprava grafů a komentářů.
# Testovací funkce, nastavení a spuštění experimentu a struktura skriptu vychází z mých předchozích úkolů (DE, PSO).
