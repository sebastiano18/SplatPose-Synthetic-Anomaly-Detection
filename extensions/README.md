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

## `dinov2/head.py` — task B6: DINOv2 nella testa della Parte 3

Domanda della consegna (estensione 2): le feature di un ViT aiutano la testa a passare dai difetti sintetici a quelli reali? E la rendono più robusta agli errori di posa e di render?

Le teste sono quelle di `detector/` (single-stream e two-stream), con gli stessi dati sintetici, loss, epoche e seed: cambia **solo il backbone**, che resta congelato. Le teste EfficientNet-B4 sono quelle di D3, lette dal Drive e mai modificate.

| File | Contenuto |
|---|---|
| `backbone.py` | DINOv2 come backbone di `detector.model.build_backbone`: `dinov2_392` (quello usato) e `dinov2_224` |
| `head.py` | training, valutazione, errori controllati, riassunto → `results/ext/dinov2_head*.csv` |

Scelte, fissate prima di vedere i risultati:

- **Blocchi 3, 6, 9 e 12**, come in B5: quattro mappe di feature, quanti i livelli di EfficientNet.
- **Stessi pixel in ingresso**: i due backbone vedono le stesse immagini a 224. `dinov2_392` le ingrandisce a 392 dentro la rete: le patch sono più fitte (28×28 invece di 16×16), ma non c'è dettaglio in più. In B5 invece il 392 partiva dalle immagini a risoluzione piena.
- **Stessa testa**: le feature si fondono a 112×112 con entrambi i backbone. Per questo in `detector/model.py` la fusione non scende sotto metà dell'uscita; con EfficientNet-B4 non cambia nulla.
- **Nessun iperparametro ritoccato** per DINOv2: valgono quelli di D3.

| Comando | Cosa fa | CSV (`setting`, `value`) |
|---|---|---|
| `train` | allena le teste DINOv2 che mancano | |
| `eval` | tutte le teste sul test reale, refs delle run `a1_*` | `dinov2_head.csv` (`<single o two>/<backbone>`, dataset); `dinov2_head_training.csv`: metriche sulla validation sintetica |
| `perturb` | teste two-stream con gli errori di B5 sui refs di `default_s0` | `dinov2_head_perturb.csv` (`two/<backbone>`, errore) |

```bash
python -m extensions.dinov2.head status
python -m extensions.dinov2.head check --classes 02Unicorn     # pochi passi veri: funziona? quanto dura?
python -m extensions.dinov2.head all --classes 02Unicorn       # train + eval + perturb
python -m extensions.dinov2.head report
```

- **Dataset**: `--dataset auto` usa `synth_unicorn_v3`, `synth_mallard_v3`, `synth_owl_v3` e `synth_cat_v3`. Devono essere gli stessi di D3.
- **Confronto alla pari**: una testa di D3 addestrata con altri dati, epoche o iperparametri non viene usata, e `status` dice cosa cambia. Non può però accorgersi di una modifica al codice di `detector/`: se cambia, vanno rifatte entrambe.
- **Teste di D3 mancanti**: si addestrano comunque quelle DINOv2, e la valutazione si completa rieseguendo. Con `--train-effnet` si addestrano qui, in cartelle separate.
- **Disconnessioni**: un training riparte dall'ultima epoca finita. Una cartella che non si può usare viene rinominata `_old<k>`, mai cancellata.

Sul Drive: teste in `detector/<dataset>_<modo>_<classe>_<backbone>_s<seed>/`, mappe in `ext_dinov2/heads/<testa>/<refs>/<classe>/`. Notebook: `notebooks/06_dinov2_b6.ipynb`. Test su CPU: `tests/test_dinov2_head.py`.

### Risultati (31 dic 2026 – 1 gen 2027, media delle 4 classi, `synth_*_v3`, seed 0, `results/ext/`)

Test reale, run ufficiali `a1_*` (image AUROC per classe, poi medie image / pixel AUROC / AUPRO):

| Metodo | Unicorn | Mallard | Owl | Cat | Image | Pixel | AUPRO |
|---|---|---|---|---|---|---|---|
| `single/effnet_b4` | 53.9 | 61.8 | 54.4 | 53.0 | 55.7 | 70.8 | 67.4 |
| `single/dinov2_392` | 50.8 | 54.9 | 51.2 | 57.1 | 53.5 | 70.7 | 63.7 |
| `two/effnet_b4` | **93.4** | **95.9** | **65.0** | 72.0 | 81.6 | **99.0** | **94.3** |
| `two/dinov2_392` | 92.2 | 94.5 | 63.3 | **76.7** | **81.7** | 98.1 | 92.6 |

Transfer sintetico → reale (validation sintetica → test reale, media delle 4 classi) e image AUROC per tipo di difetto reale:

| Metodo | Image val → test (Δ) | Pixel val → test (Δ) | Burrs | Missing | Stains |
|---|---|---|---|---|---|
| `single/effnet_b4` | 92.6 → 55.7 (−36.8) | 99.2 → 70.8 (−28.5) | 58.5 | 53.0 | 61.9 |
| `single/dinov2_392` | 94.7 → 53.5 (−41.2) | 99.6 → 70.7 (−28.8) | 63.9 | 50.2 | 50.7 |
| `two/effnet_b4` | 98.0 → 81.6 (−16.4) | 99.8 → 99.0 (−0.9) | 77.0 | **87.4** | 69.8 |
| `two/dinov2_392` | 97.0 → 81.7 (−15.4) | 99.9 → 98.1 (−1.7) | **79.7** | 86.2 | **70.1** |

Con gli errori sui refs di `default_s0` (teste `two-stream`, image AUROC media, fra parentesi la variazione rispetto a `none`):

| Errore | `two/effnet_b4` | `two/dinov2_392` |
|---|---|---|
| nessuno (`none`) | 81.9 | 82.0 |
| spostamento 2 / 4 / 8 px | 82.8 / 77.6 / 58.6 (−23.3) | 81.2 / 73.3 / **60.6** (−21.4) |
| rotazione 2° / 5° | 82.9 / 69.5 (−12.4) | 81.1 / **70.1** (−11.9) |
| sfocatura 1 / 2 px | 80.2 / **69.3** (−12.5) | 79.5 / 66.0 (−16.0) |

- **Transfer sintetico → reale:** con la testa `two-stream`, DINOv2 colma il divario di 6 punti che aveva nel confronto fisso di B5 e chiude praticamente alla pari di EfficientNet-B4 in image AUROC (**81.7** contro **81.6**, meglio su `16Cat` e `Burrs`), mentre resta leggermente sotto in localizzazione (pixel AUROC 98.1 contro 99.0, AUPRO 92.6 contro 94.3) per via della griglia più grossolana delle patch 14×14.
- **Single-stream vs two-stream:** senza render di riferimento entrambi i backbone crollano vicino al caso sul reale (53.5 e 55.7, calo di ~40 punti rispetto alla validation sintetica): il transfer dipende dal confronto con il render, non dal backbone.
- **Robustezza nella testa:** a differenza del confronto fisso (B5), nelle teste `two-stream` il vantaggio di DINOv2 sui disallineamenti grandi si riduce molto (`shift8`: 60.6 contro 58.6; `rot5`: 70.1 contro 69.5), mentre EfficientNet tiene un po' meglio su `shift4` e `blur2`. Nel complesso, nessuna delle teste addestrate solo su sintetico raggiunge ancora il confronto fisso di SplatPose (91.4): il collo di bottiglia resta il gap fra difetti sintetici e reali.
