"""
Závěrečné porovnání algoritmů na funkcích GNBG benchmarku (f6, f11, f14).

Algoritmy se nepřepisují – importují se z předchozích úkolů:
  - GA (real-valued, Gaussova mutace)  ... ../geneticky_algoritmus_II/geneticky_algoritmus_II.py
  - DE/rand/1/bin, DE/best/1/bin, jDE  ... ../diferencialni_evoluce/diferencialni_evoluce.py
  - PSO (3 varianty)                    ... ../particle_swarm_optimization/pso.py
  - SOMA ATR, ATB, ATA                  ... ../soma/soma.py

Podmínky podle zadání: 31 běhů, dimenze a MAXFES z instance (D=30, 500 000 ohodnocení pro f1-f15),
běh končí po vyčerpání MAXFES NEBO když chyba |f(x) - f*| klesne pod 1e-8.

Ukončení při dosažení přesnosti a sběr konvergence zajišťuje obal `TrackedProblem` kolem účelové
funkce, takže se uvnitř algoritmů nic nemění a všechny se měří úplně stejně.

Výsledky každého běhu se hned ukládají do results/raw/<funkce>/<algoritmus>/run_XX.npz,
takže výpočet jde přerušit (Ctrl+C) a po novém spuštění pokračuje tam, kde skončil.

Použití:
    python porovnani.py                  # spočítá chybějící běhy a vytvoří tabulky + grafy
    python porovnani.py --workers 8      # počet paralelních procesů (výchozí: počet jader)
    python porovnani.py --report-only    # jen tabulky a grafy z už uložených výsledků
"""

import os

# Každý proces počítá jeden běh, takže numpy nemá spouštět další vlákna
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import csv
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for folder in ('geneticky_algoritmus_II', 'diferencialni_evoluce', 'particle_swarm_optimization', 'soma'):
    sys.path.insert(0, os.path.join(ROOT, folder))

import geneticky_algoritmus_II as ga_mod   # noqa: E402
import diferencialni_evoluce as de_mod     # noqa: E402
import pso as pso_mod                      # noqa: E402
import soma as soma_mod                    # noqa: E402
from gnbg import GNBGInstance, load_instance  # noqa: E402

# ==========================================
# 1. NASTAVENÍ EXPERIMENTU
# ==========================================

FUNCTIONS = [6, 11, 14]
RUNS = 31
N_CHECKPOINTS = 1000            # konvergence se ukládá v 1000 rovnoměrně rozložených bodech osy FE
RESULTS_DIR = os.path.join(HERE, 'results')
RAW_DIR = os.path.join(RESULTS_DIR, 'raw')

# Parametry algoritmů jsou převzaté z předchozích úkolů (beze změny).
ALGORITHMS: List[str] = (
    ['GA (Real + Gauss)']
    + list(de_mod.VARIANTS)
    + list(pso_mod.VARIANTS)
    + list(soma_mod.VARIANTS)
)


def build_algorithm(name: str, problem, max_evals: int, seed: int):
    """Vytvoří instanci algoritmu `name` z původních tříd a jejich původního nastavení."""
    D = problem.dimension
    if name == 'GA (Real + Gauss)':
        rep = ga_mod.RealRepresentation(problem, D, ga_mod.GAUSS_P_MUTATION, 'gauss', ga_mod.GAUSS_SIGMA_REL)
        return ga_mod.GeneticAlgorithm(problem, rep, D, ga_mod.POP_SIZE, ga_mod.ELITISM, ga_mod.SELECTION,
                                       max_evals, seed=seed)
    if name in de_mod.VARIANTS:
        return de_mod.DifferentialEvolution(problem, dimension=D, pop_size=de_mod.POP_SIZE,
                                            max_evaluations=max_evals, seed=seed, **de_mod.VARIANTS[name])
    if name in pso_mod.VARIANTS:
        return pso_mod.ParticleSwarmOptimization(problem, dimension=D, pop_size=pso_mod.POP_SIZE,
                                                 max_evaluations=max_evals, seed=seed, **pso_mod.VARIANTS[name])
    if name in soma_mod.VARIANTS:
        return soma_mod.SOMA(problem, dimension=D, max_evaluations=max_evals, seed=seed,
                             **soma_mod.VARIANTS[name])
    raise ValueError(f'Neznámý algoritmus: {name}')


# ==========================================
# 2. OBAL ÚČELOVÉ FUNKCE (počítání FE, konvergence, ukončení při 1e-8)
# ==========================================

class TargetReached(Exception):
    """Vyhodí se, jakmile chyba klesne pod práh – ukončí běh libovolného algoritmu."""


class TrackedProblem:
    """
    Obal kolem GNBG instance se stejným rozhraním jako Problem z předchozích úkolů
    (name, func, lower, upper). Navíc:
      - počítá ohodnocení (FE) po jednotlivých řešeních,
      - ukládá best-so-far chybu |f - f*| v kontrolních bodech `checkpoints`,
      - po dosažení chyby < threshold vyhodí TargetReached (řešení za ním v dávce se nezapočítají).
    """

    def __init__(self, inst: GNBGInstance, checkpoints: np.ndarray):
        self.inst = inst
        self.name = inst.name
        self.lower, self.upper = inst.lower, inst.upper
        self.dimension = inst.dimension
        self.checkpoints = checkpoints
        self.curve = np.full(len(checkpoints), np.nan)
        self.fe = 0
        self.best_error = np.inf
        self.fe_reached = None
        self._next_cp = 0

    def func(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:     # SOMA se může zeptat na 0 bodů těsně po vyčerpání rozpočtu
            return np.empty(0)
        f = self.inst.func(X)
        err = np.abs(f - self.inst.optimum_value)
        running = np.minimum(self.best_error, np.minimum.accumulate(err))   # best-so-far po každém FE

        hit = np.flatnonzero(running < self.inst.threshold)
        n = len(f) if hit.size == 0 else int(hit[0]) + 1                 # počet započítaných FE

        # Zapsání kontrolních bodů, které padly do této dávky
        start, end = self.fe, self.fe + n
        cps = self.checkpoints
        j = self._next_cp
        while j < len(cps) and cps[j] <= end:
            self.curve[j] = running[cps[j] - start - 1]
            j += 1
        self._next_cp = j

        self.fe = end
        self.best_error = float(running[n - 1])
        if hit.size:
            self.fe_reached = end
            raise TargetReached
        return f

    def finish(self):
        """Doplní konvergenční křivku po předčasném ukončení (chyba už se nemění)."""
        self.curve[self._next_cp:] = self.best_error


# ==========================================
# 3. JEDEN BĚH + UKLÁDÁNÍ
# ==========================================

def slug(name: str) -> str:
    return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')


def run_path(func_index: int, alg: str, run: int) -> str:
    return os.path.join(RAW_DIR, f'f{func_index}', slug(alg), f'run_{run:02d}.npz')


def checkpoints_for(max_evals: int) -> np.ndarray:
    return np.linspace(max_evals / N_CHECKPOINTS, max_evals, N_CHECKPOINTS).round().astype(int)


def single_run(func_index: int, alg: str, run: int) -> Tuple[int, str, int, float, int, float]:
    inst = load_instance(func_index)
    problem = TrackedProblem(inst, checkpoints_for(inst.max_evals))
    algorithm = build_algorithm(alg, problem, inst.max_evals, seed=run)

    t0 = time.time()
    try:
        algorithm.run()
    except TargetReached:
        pass
    problem.finish()
    elapsed = time.time() - t0

    path = run_path(func_index, alg, run)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path[:-4] + '.tmp.npz'
    np.savez_compressed(tmp, error=problem.best_error, fe=problem.fe,
                        fe_reached=-1 if problem.fe_reached is None else problem.fe_reached,
                        curve=problem.curve, checkpoints=problem.checkpoints, seconds=elapsed)
    os.replace(tmp, path)   # atomický zápis – přerušený běh nenechá rozbitý soubor
    return func_index, alg, run, problem.best_error, problem.fe, elapsed


def run_all(functions: List[int], runs: int, workers: int):
    tasks = [(f, a, r) for f in functions for a in ALGORITHMS for r in range(runs)
             if not os.path.exists(run_path(f, a, r))]
    total = len(functions) * len(ALGORITHMS) * runs
    print(f'Hotovo {total - len(tasks)}/{total} běhů, zbývá {len(tasks)} (procesů: {workers})')
    if not tasks:
        return

    # Nejdřív nejpomalejší úlohy (SOMA ATA), ať na konci nečeká jeden proces
    tasks.sort(key=lambda t: 'All-To-All' not in t[1])
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(single_run, *t) for t in tasks]
        for done, fut in enumerate(as_completed(futures), 1):
            f, alg, r, err, fe, sec = fut.result()
            elapsed = time.time() - t0
            eta = elapsed / done * (len(tasks) - done)
            print(f'[{done:>4}/{len(tasks)}] f{f:<3} {alg:<24} run {r:>2}: chyba={err:.3e}  FE={fe:>6}  '
                  f'{sec:6.1f}s | uplynulo {elapsed / 60:5.1f} min, zbývá ~{eta / 60:5.1f} min', flush=True)


# ==========================================
# 4. VYHODNOCENÍ: TABULKA + GRAFY
# ==========================================

def load_results(func_index: int, alg: str, runs: int) -> Dict[str, np.ndarray]:
    data = [np.load(run_path(func_index, alg, r)) for r in range(runs)]
    return {
        'error': np.array([d['error'] for d in data]),
        'fe': np.array([d['fe'] for d in data]),
        'fe_reached': np.array([d['fe_reached'] for d in data]),
        'curve': np.stack([d['curve'] for d in data]),
        'checkpoints': data[0]['checkpoints'],
    }


def make_report(functions: List[int], runs: int):
    import matplotlib.pyplot as plt

    missing = [(f, a, r) for f in functions for a in ALGORITHMS for r in range(runs)
               if not os.path.exists(run_path(f, a, r))]
    if missing:
        print(f'Chybí {len(missing)} běhů – nejdřív je dopočítej (python porovnani.py).')
        return

    rows = []
    for f in functions:
        for alg in ALGORITHMS:
            res = load_results(f, alg, runs)
            e = res['error']
            rows.append({
                'Funkce': f'f{f}', 'Algoritmus': alg,
                'Mean': e.mean(), 'Std': e.std(ddof=1), 'Median': np.median(e), 'Min': e.min(), 'Max': e.max(),
                'Uspesnost': int((res['fe_reached'] > 0).sum()),
                'Mean FE': res['fe'].mean(),
            })

    # CSV (celá čísla pro další zpracování)
    csv_path = os.path.join(RESULTS_DIR, 'statistiky.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Markdown tabulka (pro protokol)
    md = [f'Chyba |f(x_best) - f*| po skončení běhu, {runs} běhů, D=30, MAXFES=500 000, práh 1e-8.',
          '"Úspěšnost" = počet běhů, které dosáhly chyby < 1e-8.', '',
          '| Funkce | Algoritmus | Průměr | Std.Dev. | Medián | Min | Max | Úspěšnost |',
          '|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f'| {r["Funkce"]} | {r["Algoritmus"]} | {r["Mean"]:.3e} | {r["Std"]:.3e} | '
                  f'{r["Median"]:.3e} | {r["Min"]:.3e} | {r["Max"]:.3e} | {r["Uspesnost"]}/{runs} |')
    md_path = os.path.join(RESULTS_DIR, 'statistiky.md')
    with open(md_path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(md) + '\n')
    print('\n'.join(md))

    # Konvergenční grafy – průměrná best-so-far chyba přes 31 běhů, osa x = počet ohodnocení
    cmap = plt.get_cmap('tab10')
    styles = {'GA': '-', 'DE': '--', 'jD': '--', 'PS': '-.', 'SO': ':'}
    for f in functions:
        fig, ax = plt.subplots(figsize=(11, 6.5))
        for i, alg in enumerate(ALGORITHMS):
            res = load_results(f, alg, runs)
            ax.plot(res['checkpoints'], res['curve'].mean(axis=0), label=alg, color=cmap(i),
                    linestyle=styles[alg[:2]], linewidth=2)
        ax.set_yscale('log')
        ax.set_title(f'GNBG f{f}: průměrná konvergence ({runs} běhů, D=30)')
        ax.set_xlabel('Počet ohodnocení účelové funkce (FE)')
        ax.set_ylabel('Průměrná chyba |f(x_best) - f*| (log)')
        ax.grid(True, which='both', linestyle=':', alpha=0.6)
        ax.legend(fontsize=9, ncol=2)
        path = os.path.join(RESULTS_DIR, f'f{f}_convergence.png')
        fig.savefig(path, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'[+] Graf uložen do: {path}')

    # Boxploty finálních chyb
    fig, axes = plt.subplots(1, len(functions), figsize=(7 * len(functions), 7))
    for ax, f in zip(np.atleast_1d(axes), functions):
        data = [load_results(f, alg, runs)['error'] for alg in ALGORITHMS]
        ax.boxplot(data, tick_labels=ALGORITHMS)
        ax.set_yscale('log')
        ax.set_title(f'f{f} – finální chyba ({runs} běhů)')
        ax.grid(True, which='both', linestyle=':', alpha=0.6)
        ax.tick_params(axis='x', labelrotation=60, labelsize=8)
    path = os.path.join(RESULTS_DIR, 'boxplot_final.png')
    fig.savefig(path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'[+] Boxploty uloženy do: {path}')
    print(f'[+] Tabulky: {md_path}, {csv_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Závěrečné porovnání algoritmů na GNBG')
    parser.add_argument('--functions', type=int, nargs='+', default=FUNCTIONS)
    parser.add_argument('--runs', type=int, default=RUNS)
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    if not args.report_only:
        run_all(args.functions, args.runs, args.workers)
    make_report(args.functions, args.runs)

# Proč to běží tak rychle (asi 3 minuty místo několika hodin):
# Původní GNBG kód z repozitáře jsem nepoužil přímo, výpočet funkce je přepsaný v gnbg.py. Vzorec je
# pořád stejný, jen se počítá jinak:
#   - původní kód bere řešení po jednom ve smyčce, tady se spočítá celá populace najednou přes matice
#   - původní kód si po každém ohodnocení kopíruje celou historii (np.append), takže je čím dál pomalejší,
#     tady se ukládá jen 1000 bodů z průběhu
#   - běží víc procesů najednou (já to pouštěl na 8)
# Jedno ohodnocení tak trvá asi 1 mikrosekundu, v původním kódu 26 až 104 (ke konci běhu nejvíc).
# Na výsledky to vliv nemá, s původním kódem vyšly stejné hodnoty (rozdíl je jen zaokrouhlení).
# Počet ohodnocení je pořád podle zadání, 500 000 na běh, nebo míň, když chyba klesne pod 1e-8.
#
# Když skript skončí hned za pár sekund, tak nic nepočítal, jen načetl hotové běhy z results/raw
# a udělal z nich tabulky a grafy. Pro nový výpočet je potřeba složku results/raw smazat nebo přejmenovat.

# Při práci jsem využil Claude Opus 5.5.
# AI jsem využil ke stěžejním částem: přepis výpočtu GNBG funkcí do matic (gnbg.py), skript pro spouštění
# a ukládání běhů, příprava tabulek, grafů a komentářů, návrh protokolu a kontrola proti původnímu GNBG kódu.
# Samotné algoritmy (GA, DE, PSO, SOMA) a jejich nastavení jsou z mých předchozích úkolů.