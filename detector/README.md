# detector/ — owner: D (Parte 3)

Testa leggera su EfficientNet-B4 congelata: **single-stream** (solo immagine) vs **two-stream** (immagine + render + differenza). Training solo su sintetico, selezione solo sulla validation sintetica, valutazione sul test set reale di MAD-Sim con la stessa `common.eval.evaluate()` di SplatPose.

Notebook: [`notebooks/04_detector.ipynb`](../notebooks/04_detector.ipynb) (Colab, T4). Test su CPU: `python -m pytest tests/test_detector.py`.

## Moduli

| File | Contenuto |
|---|---|
| `model.py` | backbone congelato (EfficientNet-B4 di SplatPose, blocchi 1/5/9/21, stride 2–16, canali 24/32/56/160) e testa |
| `data.py` | `SyntheticDataset` (contratto §6), `Placeholder2DDataset` (D1), `MADTestDataset` (test reale + `refs` di A) |
| `placeholder.py` | difetti 2D incollati sulle immagini di training: Stains, Missing, Burrs |
| `train.py` | loss, training riprendibile, selezione del checkpoint sulla validation sintetica |
| `infer.py` | mappe sul test reale, valutazione, righe in `results/p3/*.csv` |
| `experiments.py` | Tab. 2, baseline 2D, le domande Q1–Q4 e l'ablation `localaug` (§10) |
| `report.py` | Tab. 2 (Markdown/LaTeX), tabelle per tipo, curva Q3, matrice Q4, figure qualitative |
| `alignment.py` | analisi del divario con SplatPose su Owl e Cat (notebook §9): falsi allarmi, allineamento delle sagome foto/riferimento, riferimento spostato, disallineamento visto in training, differenza di aspetto foto/render dentro l'oggetto (test e training), difetti mancati, differenza di aspetto aggiunta al riferimento, parti della differenza (morbida/fine, spigoli, punti luminosi) e legame col punteggio (§11), controllo visivo delle pose di Cat (§11.3), score di immagine massimo contro top-k (§11.4). "Foto" = immagine di test MAD-Sim, un render Blender. Solo analisi, nessun training |

## Modello

- **Backbone**: lo stesso modulo e gli stessi pesi ImageNet del `ModelHelper` di SplatPose (`PAD_utils/config_effnet.yaml`), costruito direttamente per non importare LoFTR. Congelato e sempre in `eval()`.
- **Testa** (uguale per le due varianti): per ogni livello una 1×1 conv → 32 canali, upsampling a 112×112, concatenazione, due 3×3 conv (64 canali) + BN + ReLU, 1×1 conv → logit, upsampling a 224. Circa 120k parametri (single) e 137k (two).
- **Input**: single-stream `f(I)`; two-stream `[f(I), f(R), |f(I) − f(R)|]` per livello. È l'unica differenza fra le due varianti.
- **Loss**: focal (γ = 2) + Dice. Bias iniziale del logit a prior 0.01: i difetti coprono pochissimi pixel.
- **Ottimizzazione**: AdamW, lr 1e-3, cosine, 30 epoche, batch 16, early stopping (patience 8), AMP.
- **Mappa salvata**: sigmoide grezza a 224, senza filtro né normalizzazione. Filtro σ = 4 e score = max li applica `evaluate()`.

## Dati di training

- **Sintetico** (`synthetic/<dataset>/<classe>`, prodotto da C): split train/validation per `edit_id` già nell'`index.csv`.
  - Riferimento: `ref_jitter.png` con probabilità 0.5, così la testa vede piccoli errori di posa come al test.
  - **Coppie pulite**: con probabilità 0.25 un campione diventa (render pulito, render pulito con jitter, maschera vuota). È un negativo che insegna a ignorare le differenze che non sono difetti. In validation se ne aggiunge una per ogni vista.
  - Viste con difetto invisibile (< 10 px): restano come negativi, con la loro maschera.
  - Augmentation: flip orizzontale coerente su immagine/ref/maschera; piccola sfocatura o nitidezza e luminosità/contrasto sulla **sola** immagine, perché al test l'immagine è un render Blender nitido e il riferimento un render dello splat.
  - Solo nell'ablation `localaug` (notebook §10, spenta altrove): con probabilità 0.5 il riferimento riceve una variazione di luminosità morbida (12 px) che cambia da zona a zona dell'oggetto, ampiezza ≤ 0.03, su tutto l'oggetto, difetto compreso: le etichette non cambiano e non resta un buco attorno al difetto che la testa potrebbe usare come scorciatoia (`data.local_appearance`).
- **Segnaposto 2D** (D1): difetti incollati sulle immagini di training di MAD (80 % delle immagini per il training, 20 % per la validation). Il riferimento è l'immagine pulita con spostamento ≤ 1.5 px, rotazione ≤ 1° e sfocatura leggera. Serve come baseline in più: **difetti 2D incollati vs difetti 3D dallo splat**.

## Regole rispettate

- Il test set di MAD serve **solo** per valutare: epoca, early stopping e iperparametri si scelgono sulla validation sintetica (media di Image AUROC, Pixel AUROC e Pixel AP).
- Q1/Q2: la validation contiene gli stessi tipi del training; i tipi esclusi non si guardano mai.
- Q3: si tengono edit interi in ordine casuale; solo l'ultimo viene tagliato per arrivare al numero esatto di viste (es. 100 = 4 edit interi da 24 viste + 4 viste del quinto).

## Output

```
$SPLATPOSE_ROOT/detector/<esperimento>/
├── meta.json            # config completa, dati usati, commit, parametri addestrabili
├── checkpoint.pt        # solo la testa, epoca migliore sulla validation sintetica
├── history.json         # loss e metriche di validation per epoca
├── done.json
└── <classe>/{anomaly_maps.npy, metrics.json}
results/p3/{tab2, q1_types, q2_leave_one_out, q3_size, q4_cross_object, ablation_local_aug}.csv
```

Nomi degli esperimenti: `<dataset>_<single|two>_<classe>[_only_Stains|_without_Burrs|_n300]_s<seed>`, `2d_<mode>_<classe>_s<seed>`, `<dataset>_<mode>_without<classe>_s<seed>` (Q4, 3 → 1; con un dataset per classe il nome usa le parti comuni, es. `synth_mix_v3`).

Nei CSV, `setting@<tipo>` sono le metriche su immagini `good` + quel tipo reale (Q1, Q2).

Validation: pixel AUROC e AP sono calcolati in modo esatto (stessi valori di sklearn) ma con poca memoria (`train.pixel_metrics`): si ordinano solo i pixel normali e ogni pixel difettoso si colloca con una ricerca binaria; le mappe della validation sono elaborate batch per batch, senza tenerle tutte in RAM. Serve per Q4 3 → 1, dove la validation ha 224M pixel e sklearn, che li ordina tutti insieme a un indice, esaurisce la RAM di Colab. Le metriche sul test reale non cambiano.

## Comandi

```bash
python -m detector.experiments splatpose                           # riga SplatPose della Tab. 2
python -m detector.experiments twod                                # D1, baseline 2D
python -m detector.experiments tab2 --dataset $DS                  # Tab. 2
python -m detector.experiments q1   --dataset $DS --modes two
python -m detector.experiments q2   --dataset $DS --modes two
python -m detector.experiments q3   --dataset $DS --modes two
python -m detector.experiments q4   --dataset $DS --modes two
python -m detector.experiments localaug --dataset $DS --modes two  # ablation §10
```

`--dataset` è un solo nome valido per tutte le classi (es. `synth_v1`) oppure una mappa per classe, come quella dei dataset congelati:
`DS=02Unicorn=synth_unicorn_v3,03Mallard=synth_mallard_v3,07Owl=synth_owl_v3,16Cat=synth_cat_v3`.

`--run` sceglie il run di SplatPose che fornisce i `refs` del test. Ogni classe ha il suo run (es. `a1_03mallard_30k_uint8_s0`), quindi:
- il default `auto` prende, per ogni classe, l'unico `runs/*/<classe>` che contiene `refs/`, e si ferma se ne trova più di uno;
- altrimenti si passa una mappa: `--run 02Unicorn=a1_02unicorn_30k_uint8_wsl_pose,03Mallard=a1_03mallard_30k_uint8_s0,...`;
- oppure un solo nome, se vale per tutte le classi.

Ogni comando salta quello che è già fatto e riprende un training interrotto dall'ultima epoca finita.

## Dipendenze dagli altri

- **A**: `runs/<run>/<classe>/refs/`, un run per classe, (la two-stream) e `anomaly_maps.npy` (riga SplatPose della Tab. 2). I `refs` si leggono sia come `000012.png` (pipeline di A) sia come `12.png` (contratto §4).
- **C**: `synthetic/<dataset>/<classe>/` con `image`, `ref`, `ref_jitter`, `mask`, `edit.json` (campo `defect_type`). Per Q3 basta **un** dataset grande: `--edits 52 --views 24` dà ≈ 3700 viste per classe, ≈ 3000 nello split di train; la curva si ottiene sottocampionando edit interi (la variante `sizes` del generatore non serve).
- **B6** (DINOv2 nella testa): aggiungere un backbone in `model.build_backbone` che restituisca una lista di mappe di feature; il resto non cambia.
