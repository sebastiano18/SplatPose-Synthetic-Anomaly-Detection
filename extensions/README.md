# extensions/ — owner: B (DINOv2), A (VGGT/MASt3R, stretch)

## `dinov2/` — task B5: DINOv2 nel confronto fisso

Domanda della consegna (estensione 2): le feature di un ViT rendono il confronto più robusto ai piccoli errori di render e di posa?

SplatPose confronta immagine di test e render di riferimento con EfficientNet-B4: distanza fra le feature di 4 livelli, più la distanza fra i pixel. Qui lo stesso confronto si fa con **DINOv2 ViT-S/14** (`torch.hub`, `facebookresearch/dinov2`). Per ogni blocco scelto si calcola `1 − coseno` fra i token delle patch delle due immagini, si fa la media sui blocchi e si porta la mappa a 224 con interpolazione bilineare. Poi c'è la stessa `evaluate()` di tutti gli altri metodi.

Nessun rendering e nessuna stima di posa: si usano solo le immagini di test e i `refs/` già salvati dalle run.

| File | Contenuto |
|---|---|
| `scorers.py` | `EffNetScorer` (lo stesso codice delle mappe salvate), `DinoScorer`, le configurazioni |
| `perturb.py` | errori controllati sui refs: spostamento, rotazione, sfocatura |
| `run.py` | gli esperimenti, riprendibili → `results/ext/dinov2_*.csv` |

Le configurazioni, fissate prima di guardare i risultati:

| Nome | Input | Blocchi confrontati |
|---|---|---|
| `dinov2_392_b12` | 392 px (28×28 patch) | l'ultimo |
| `dinov2_392_b3-6-9-12` | 392 px | 3, 6, 9, 12: quattro profondità, come i quattro livelli di EfficientNet |
| `dinov2_224_b3-6-9-12` | 224 px (16×16 patch) | 3, 6, 9, 12 |

Il confronto di robustezza usa `dinov2_392_b3-6-9-12`. 392 è un multiplo di 14 e sta sotto i 400 px dei refs, quindi né il test né il ref vengono ingranditi.

| Esperimento | Riferimenti | CSV (`setting`, `value`) |
|---|---|---|
| `main` | run ufficiali `a1_*` | `dinov2_main.csv` (metodo, run) |
| `runs` | B3/B4: `k25`, `k100`, 3k e 7k iterazioni (Unicorn: `b3unicorn*`), 42 e 105 viste, più la run senza errori di ogni gruppo | `dinov2_runs.csv` (`<metodo>/<gruppo>`, valore dell'ablation) |
| `perturb` | refs di `default_s0` con `shift2/4/8` px, `rot2/5` gradi, `blur1/2` px (a 224) | `dinov2_perturb.csv` (metodo, perturbazione) |

Per EfficientNet senza perturbazioni si usano le mappe salvate da SplatPose. `check` verifica che le mappe ricalcolate qui coincidano con quelle salvate: così, nelle perturbazioni, i due metodi differiscono solo per il confronto.

```bash
python -m extensions.dinov2.run status
python -m extensions.dinov2.run check --classes 02Unicorn
python -m extensions.dinov2.run all --classes 02Unicorn       # main + runs + perturb
python -m extensions.dinov2.run report
```

Le mappe stanno sul Drive in `ext_dinov2/<metodo>/<run>[+<perturbazione>]/<classe>/`, con `meta.json` e `metrics.json`. Notebook: `notebooks/05_dinov2_b5.ipynb`. Test su CPU: `tests/test_dinov2.py`.
