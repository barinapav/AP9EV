# Particle swarm optimization (PSO)

Pavel Bařina, AP9EV

Kód: `pso.py`

## 1) Verze PSO

Všechny 3 verze jsou v jedné třídě `ParticleSwarmOptimization`, liší se jen parametry `w`, `c1`, `c2` a topologií.

Rychlost a pozice: `v(i+1) = w·v(i) + c1·Rand·(pBest − x(i)) + c2·Rand·(gBest − x(i))`, `x(i+1) = x(i) + v(i+1)`. Rand je pro každou složku vektoru nové číslo z U(0, 1).

- **Lineárně klesající w:** `w = w_start − (w_start − w_end)·i/n`, w = 0.8 → 0.3, c1 = c2 = 2, globální topologie (hvězda)
- **Konstantní w, globální:** w = 0.7, c1 = c2 = 1.49618, globální topologie (hvězda)
- **Konstantní w, kruhová:** w = 0.7, c1 = c2 = 1.49618, kruhová topologie s velikostí sousedství N = 3. Částice přejímá gBest od 3 sousedů vlevo a 3 vpravo podle ID (a od sebe), indexy jsou modulo NP, takže je to opravdu kruh.

U všech variant platí:

- v(0) = 0, `v_max = 0.2·Range` (každá složka rychlosti se ořízne na [−v_max, v_max])
- ošetření hranic: když částice vyletí z prostoru, vrátí se na hranici a ta složka rychlosti se vynuluje
- ukončovací podmínka je MAXFES, n (počet iterací pro výpočet w) se dopočítá z MAXFES a NP

## 2) Konvergence

Testoval jsem na funkcích Sphere, Rosenbrock a Schwefel. D = 10, NP = 50, MAXFES = 100 000 a 30 běhů. V grafech je průměr nejlepší nalezené hodnoty.

![Sphere](results/sphere_convergence.png)

![Rosenbrock](results/rosenbrock_convergence.png)

![Schwefel](results/schwefel_convergence.png)

![Boxploty](results/boxplot_final.png)

Medián výsledků z 30 běhů:

| Funkce | w = 0.8 → 0.3, global | w = 0.7, global | w = 0.7, ring N=3 |
|---|---|---|---|
| Sphere | 1.5e-95 | 1.8e-127 | 9.2e-91 |
| Rosenbrock | 2.74 | 0.0171 | 0.150 |
| Schwefel | 533 | 1184 | 809 |

Sphere zvládnou všechny, nejlíp w = 0.7 global. Rosenbrock: nejlepší medián má w = 0.7 global, ale občas se zasekne kolem 4. Ring je pomalejší, ale stabilní (0.10–0.27). Nejhorší je w = 0.8 → 0.3. Schwefela nevyřešila žádná, nejblíž je w = 0.8 → 0.3, nejhorší w = 0.7 global.
