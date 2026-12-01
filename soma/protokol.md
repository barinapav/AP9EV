# SOMA

Pavel Bařina, AP9EV

Kód: `soma.py`

## 1) Verze SOMA

Všechny 3 verze jsou v jedné třídě `SOMA`, liší se jen tím, kdo je Leader.

Jedinec jde k Leaderovi po krocích: `x(t) = x_start + (x_L − x_start)·t·PRTVector`, t jde od Step do PathLength. PRTVector (1 když rnd < PRT, jinak 0) se losuje v každém kroku znova. Jedinec se pak přesune na nejlepší místo na cestě, pokud je lepší než start.

- **All-To-Random:** Leader je v každé migraci náhodný jedinec
- **All-To-Best:** Leader je nejlepší jedinec
- **All-To-All:** jedinec jde postupně ke všem ostatním, vždycky začíná ze své původní pozice. Populace se aktualizuje až na konci migrace.

Nastavení: PathLength = 3, Step = 0.11, PRT = 0.3 (podle přednášky). NP = 30 pro ATR a ATB, NP = 10 pro ATA, protože ATA je hodně drahá. Když jedinec vyletí z prostoru, ta souřadnice se vylosuje znova. Končí se po MAXFES.

Výpočet jsem zkontroloval na příkladu ze schématu SOMA a vyšly stejné hodnoty.

## 2) Konvergence

Funkce Sphere, Rosenbrock a Schwefel, D = 10, MAXFES = 100 000, 30 běhů. V grafech je průměr nejlepší nalezené hodnoty.

![Sphere](results/sphere_convergence.png)

![Rosenbrock](results/rosenbrock_convergence.png)

![Schwefel](results/schwefel_convergence.png)

![Boxploty](results/boxplot_final.png)

Medián z 30 běhů:

| Funkce | All-To-Random | All-To-Best | All-To-All |
|---|---|---|---|
| Sphere | 2.0e-26 | 3.6e-38 | 8.5e-16 |
| Rosenbrock | 4.78 | 2.32 | 3.96 |
| Schwefel | 1.3e-4 | 1.3e-4 | 1.3e-4 |

Sphere zvládnou všechny, nejrychlejší je ATB, nejpomalejší ATA (stihne jen asi 41 migrací). Rosenbrocka nevyřešila žádná, nejlíp je na tom ATB. Schwefel jde SOMA mnohem líp než PSO: ATR našla minimum ve všech bězích, ATB a ATA se párkrát zasekly na 118.
