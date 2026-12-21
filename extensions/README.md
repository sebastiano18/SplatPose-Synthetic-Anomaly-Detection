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
| `figure.py` | la figura del report → `report/figures/b5_robustness*.{pdf,png}` |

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
python -m extensions.dinov2.figure                  # image AUROC
python -m extensions.dinov2.figure --metric aupro   # AUPRO
```

Le mappe stanno sul Drive in `ext_dinov2/<metodo>/<run>[+<perturbazione>]/<classe>/`, con `meta.json` e `metrics.json`. Notebook: `notebooks/05_dinov2_b5.ipynb`. Test su CPU: `tests/test_dinov2.py`.

### Risultati (21 dic 2026, media delle 4 classi, `results/ext/`)

Senza errori, run ufficiali `a1_*` (image AUROC / pixel AUROC / AUPRO):

| Metodo | Image | Pixel | AUPRO |
|---|---|---|---|
| EfficientNet-B4 | **91.4** | **99.4** | **95.3** |
| `dinov2_392_b12` | 78.1 | 98.2 | 91.6 |
| `dinov2_392_b3-6-9-12` | 85.5 | 99.0 | 94.7 |
| `dinov2_224_b3-6-9-12` | 86.2 | 98.8 | 93.0 |

Con gli errori (image AUROC, fra parentesi il calo rispetto allo stesso metodo senza errori, refs di `default_s0` o run di B3/B4):

| Errore | EfficientNet | DINOv2 392, blocchi 3-6-9-12 |
|---|---|---|
| nessuno | 91.7 | 85.9 |
| spostamento 2 / 4 / 8 px | 90.4 / 82.6 / 64.5 (−27.2) | 84.2 / 81.7 / **72.2** (−13.7) |
| rotazione 2° / 5° | 90.6 / 72.0 (−19.7) | 84.8 / **77.9** (−8.0) |
| sfocatura 1 / 2 px | 90.9 / **86.8** (−4.9) | 85.6 / 78.5 (−7.4) |
| 100 / 25 passi di posa | 87.6 / 58.6 (−33.2) | 82.8 / **65.7** (−20.1) |
| 3DGS 7k / 3k iterazioni | 90.4 / **88.8** (−2.9) | 83.3 / 80.5 (−5.4) |
| 105 / 42 viste | 88.0 / **78.1** (−13.6) | 82.6 / 74.2 (−11.7) |

- Sui disallineamenti grandi (spostamento ≥ 4–8 px, rotazione 5°, posa poco raffinata) DINOv2 perde circa la metà ed è migliore in assoluto; con gli errori piccoli del funzionamento normale (posa a 175 passi) resta sotto di circa 6 punti. Il calo minore vale in tutte e 4 le classi per spostamento di 8 px e rotazione di 5°, ma su Owl e Cat parte già basso.
- Agli artefatti del render (sfocatura, 3DGS poco addestrato) DINOv2 è più sensibile.
- In AUPRO i due metodi sono quasi pari (95.3 contro 94.7) e degradano allo stesso modo: la differenza sta nel punteggio dell'immagine (il massimo della mappa), che con DINOv2 è più rumoroso sulle immagini buone; la classe più colpita è Owl (75.7 contro 87.5).
