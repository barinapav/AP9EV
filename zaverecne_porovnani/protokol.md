# Závěrečné porovnání algoritmů (GNBG)

Pavel Bařina, AP9EV

Kód: `porovnani.py` (experiment, tabulky, grafy), `gnbg.py` (načtení a výpočet GNBG funkcí)

## 1) Nastavení

Funkce GNBG benchmarku: **f6, f11, f14** (všechny D = 30, prostor [−100, 100]^30, MAXFES = 500 000).

Algoritmy jsem nepřepisoval, importují se z předchozích úkolů se stejným nastavením:

| Algoritmus | Nastavení |
|---|---|
| GA (Real + Gauss) | NP = 100, elitismus 10 %, pořadová selekce, jednobodové křížení, Gauss mutace p = 0.1, σ = 1 % rozsahu |
| DE/rand/1/bin, DE/best/1/bin | NP = 50, F = 0.5, CR = 0.8 |
| jDE (rand/1/bin) | NP = 50, τ1 = τ2 = 0.1, F ∈ [0.1, 0.9], CR ∈ [0, 1] |
| PSO w=0.8→0.3, global | NP = 50, c1 = c2 = 2 |
| PSO w=0.7, global / ring N=3 | NP = 50, c1 = c2 = 1.49618 |
| SOMA ATR, ATB / ATA | NP = 30 / 10, PathLength = 3, Step = 0.11, PRT = 0.3 |

Každý algoritmus běžel 31× na každé funkci (seed = číslo běhu). Běh končí po 500 000 ohodnoceních nebo když chyba |f − f\*| klesne pod 1e-8. To hlídá obal kolem účelové funkce (`TrackedProblem`), takže se všechny algoritmy měří stejně a jejich kód se nemusel měnit. Ten samý obal ukládá i průběh nejlepší chyby podle počtu ohodnocení (FE), proto na ose x v grafech sedí počet FE pro všechny algoritmy.

Původní Python kód GNBG počítá každé řešení zvlášť ve smyčce, takže jsem vzorec přepsal maticově. Porovnal jsem to s původní třídou `GNBG` z repozitáře na 2000 bodech pro každou funkci a hodnoty vyšly stejně (rozdíl je jen zaokrouhlení). `python gnbg.py` je jen rychlá kontrola, že maticový výpočet sedí se vzorcem počítaným po jednom řešení a že f(x\*) = f\*.

Každý běh se hned ukládá do `results/raw/` (npz), takže výpočet jde přerušit a znovu spustit. Celé to na 8 procesech trvalo asi 3 minuty.

## 2) Výsledky

Hodnoty jsou finální chyby |f(x_best) − f\*| z 31 běhů (celá tabulka i s počtem úspěšných běhů je v `results/statistiky.md` a `results/statistiky.csv`).

| Funkce | Algoritmus | Průměr | Std.Dev. | Medián | Min | Max |
|---|---|---|---|---|---|---|
| f6 | GA (Real + Gauss) | 1.809e+00 | 7.382e-02 | 1.832e+00 | 1.622e+00 | 1.904e+00 |
| f6 | DE/rand/1/bin | 1.295e+00 | 1.052e-01 | 1.323e+00 | 1.031e+00 | 1.425e+00 |
| f6 | DE/best/1/bin | 2.777e+00 | 7.618e-02 | 2.769e+00 | 2.602e+00 | 2.897e+00 |
| f6 | jDE (rand/1/bin) | 7.421e-01 | 8.978e-02 | 7.403e-01 | 5.877e-01 | 8.952e-01 |
| f6 | PSO w=0.8->0.3, global | 1.491e+00 | 4.876e-01 | 1.390e+00 | 7.701e-01 | 2.747e+00 |
| f6 | PSO w=0.7, global | 1.483e+00 | 4.148e-01 | 1.417e+00 | 1.114e+00 | 2.783e+00 |
| f6 | PSO w=0.7, ring N=3 | 1.319e+00 | 9.210e-02 | 1.327e+00 | 1.042e+00 | 1.458e+00 |
| f6 | SOMA All-To-Random | 1.464e+00 | 1.847e-01 | 1.420e+00 | 1.273e+00 | 2.315e+00 |
| f6 | SOMA All-To-Best | 1.292e+00 | 1.093e-01 | 1.321e+00 | 1.013e+00 | 1.431e+00 |
| f6 | SOMA All-To-All | 1.418e+00 | 1.009e-01 | 1.402e+00 | 1.266e+00 | 1.727e+00 |
| f11 | GA (Real + Gauss) | 1.394e+04 | 6.413e+03 | 1.177e+04 | 4.818e+03 | 2.998e+04 |
| f11 | DE/rand/1/bin | 8.882e-09 | 7.923e-10 | 8.957e-09 | 6.817e-09 | 9.930e-09 |
| f11 | DE/best/1/bin | 8.441e+03 | 3.601e+03 | 6.957e+03 | 3.502e+03 | 1.622e+04 |
| f11 | jDE (rand/1/bin) | 2.411e-07 | 1.292e-06 | 9.543e-09 | 7.319e-09 | 7.201e-06 |
| f11 | PSO w=0.8->0.3, global | 8.755e+02 | 1.565e+03 | 1.204e+02 | 3.743e+00 | 4.656e+03 |
| f11 | PSO w=0.7, global | 7.759e+03 | 5.918e+03 | 6.167e+03 | 9.653e+02 | 2.252e+04 |
| f11 | PSO w=0.7, ring N=3 | 7.695e+00 | 1.712e+01 | 2.869e-01 | 2.076e-08 | 8.072e+01 |
| f11 | SOMA All-To-Random | 2.443e+01 | 4.593e+01 | 3.938e+00 | 8.875e-03 | 2.176e+02 |
| f11 | SOMA All-To-Best | 8.020e+01 | 1.363e+02 | 9.121e+00 | 3.033e-05 | 5.192e+02 |
| f11 | SOMA All-To-All | 2.418e+02 | 3.847e+02 | 9.031e+01 | 6.310e-02 | 1.684e+03 |
| f14 | GA (Real + Gauss) | 1.300e+04 | 3.167e+03 | 1.228e+04 | 9.664e+03 | 2.351e+04 |
| f14 | DE/rand/1/bin | 3.925e+01 | 5.818e+01 | 1.001e+01 | 2.366e-01 | 2.328e+02 |
| f14 | DE/best/1/bin | 8.401e+03 | 3.182e+03 | 8.477e+03 | 2.902e+03 | 1.578e+04 |
| f14 | jDE (rand/1/bin) | 1.564e+02 | 1.969e+02 | 1.125e+02 | 2.620e+00 | 1.084e+03 |
| f14 | PSO w=0.8->0.3, global | 2.308e+03 | 1.662e+03 | 1.637e+03 | 3.056e+02 | 7.319e+03 |
| f14 | PSO w=0.7, global | 1.056e+04 | 4.402e+03 | 1.027e+04 | 3.986e+03 | 1.989e+04 |
| f14 | PSO w=0.7, ring N=3 | 2.393e+03 | 1.880e+03 | 1.761e+03 | 4.868e+02 | 6.842e+03 |
| f14 | SOMA All-To-Random | 1.397e+03 | 6.390e+02 | 1.229e+03 | 3.387e+02 | 2.700e+03 |
| f14 | SOMA All-To-Best | 1.132e+03 | 9.381e+02 | 8.661e+02 | 2.844e+02 | 4.678e+03 |
| f14 | SOMA All-To-All | 2.637e+03 | 1.284e+03 | 2.221e+03 | 8.514e+02 | 4.957e+03 |

## 3) Průměrná konvergence (bonus)

V grafu je průměr nejlepší chyby z 31 běhů, osa x je počet ohodnocení účelové funkce.

![f6](results/f6_convergence.png)

![f11](results/f11_convergence.png)

![f14](results/f14_convergence.png)

![Boxploty](results/boxplot_final.png)

## 4) Shrnutí

- **f11:** jediná funkce, kde něco dosáhlo prahu 1e-8. DE/rand/1/bin ve všech 31 bězích (v průměru za 86 000 FE), jDE ve 30 z 31 (průměrně 79 000 FE). Ostatní algoritmy zůstaly výrazně výš, nejblíž byl PSO s kruhovou topologií.
- **f14:** nejlepší je DE/rand/1/bin (medián 10), pak jDE. SOMA a PSO skončily kolem 10^3, GA, DE/best a PSO s konstantním w a globální topologií kolem 10^4.
- **f6:** všechny algoritmy skončily s chybou mezi 0.6 a 3 a rozdíly jsou malé. Nejlépe vyšla jDE, nejhůř DE/best/1/bin.
- Varianty, které táhnou celou populaci k jednomu nejlepšímu jedinci (DE/best/1, PSO w=0.7 global, GA s malou mutací), předčasně zkonvergují a pak už se nezlepšují. V 30D to vadí víc než u předchozích úkolů v 10D.
- Celkově nejlépe dopadla DE/rand/1/bin a jDE, nejhůř GA a DE/best/1/bin.
