# Contratto dati — v1

Questi formati sono l'interfaccia fra i quattro workstream. Chi produce un artefatto lo salva **esattamente così**, chi lo usa può contarci.

**Il contratto è codice.** Le regole qui sotto sono implementate nel pacchetto [`common/`](../common/) e verificate dai test in [`tests/test_common.py`](../tests/test_common.py). Si leggono e si scrivono gli artefatti condivisi **solo** attraverso quelle funzioni. Per cambiare una regola: issue con label `contract`, avviso a tutti, aggiornamento di codice + test + questo file nella stessa PR.

```powershell
python -m pytest
```

| Modulo | Owner | Contenuto |
|---|---|---|
| `common/paths.py` | A (Federico) | percorsi sul Drive condiviso, classi del progetto |
| `common/poses.py` | A (Federico) | convenzione delle pose e conversioni |
| `common/io.py` | B (Marco) | immagini, maschere, mappe, indice del test set, metadati, split |
| `common/eval.py` | B (Marco) | post-processing e metriche, uguali per tutti i metodi |

---

## 1. Dove stanno i file

La radice del Drive si legge dalla variabile d'ambiente **`SPLATPOSE_ROOT`** (nessun percorso scritto nel codice). Su Colab:

```python
import os; os.environ["SPLATPOSE_ROOT"] = "/content/drive/MyDrive/SplatPose_shared"
```

```
$SPLATPOSE_ROOT/
├── data/
│   ├── MAD-Sim/                     # originale, non si modifica
│   ├── MAD-Sim_3dgs/                # output di prepare_lego_ad.py
│   ├── MAD-Sim_Subsets/             # output di prepare_subset_lego_ad.py (ablation viste)
│   └── loftr/indoor_ds_new.ckpt
├── splats/<run>/<classe>/           # §3
├── runs/<run>/<classe>/             # §4
├── synthetic/<dataset>/<classe>/    # §6
└── detector/<esperimento>/          # checkpoint e mappe della testa
```

- `<classe>`: nomi MAD, `02Unicorn`, `03Mallard`, `07Owl`, `16Cat` (`common.paths.CLASSES`).
- `<run>`: configurazione + seed, ad es. `default_s0`, `iters7k_s0`, `views42_s0`, `k100_s0`.
- `<dataset>`: nome **con versione**, ad es. `synth_v1`. Un dataset usato per un risultato riportato **non si modifica più**: se cambia diventa `synth_v2`.
- Nella repo vanno solo codice, `test_index.csv` e metriche (`results/`).

## 2. Convenzioni globali

| Cosa | Regola | Dove |
|---|---|---|
| **Pose** | Matrice 4×4 **camera-to-world in convenzione Blender/NeRF** (x destra, y su, la camera guarda verso −z), come `transforms.json` di MAD. `float64`. | `common.poses` |
| Pose di SplatPose | SplatPose non sposta la camera ma la nuvola (`xyz @ R_obj + T_obj`). Si salva la **posa di camera equivalente** con `splatpose_to_c2w(c2w_coarse, R_obj, T_obj)`. | `common.poses` |
| **Risoluzione di salvataggio** | 400×400 per tutte le immagini e maschere che produciamo (render, sintetico). | `io.STORE_SIZE` |
| **Risoluzione di valutazione** | 224×224 per mappe, maschere di valutazione e metriche. | `io.EVAL_SIZE` |
| Ridimensionamento | Sempre con `io.load_image` (PIL bilineare con antialias, come l'evaluation originale). Mai `interpolate` o `cv2.resize` per conto proprio. | `io.load_image` |
| Sfondo | Bianco. I PNG con trasparenza vengono composti su bianco al caricamento. | `io.BACKGROUND` |
| **Tipi di difetto** | Stringa `defect_type` ∈ {`good`, `Burrs`, `Missing`, `Stains`}, uguale ai nomi delle cartelle MAD, ovunque (reale e sintetico). L'etichetta binaria `label` (0/1) è una colonna separata. Mai codici numerici. | `io.DEFECT_TYPES` |
| Formati | Immagini e maschere PNG 8 bit · mappe `.npy` float16 · pose `.npy` float64 · metadati JSON · indici CSV | |
| **Provenienza** | Ogni cartella di output contiene `meta.json` scritto con `io.write_meta(...)`: commit git, data UTC, configurazione, splat usato, seed. | `io.write_meta` |

Nota sulle risoluzioni nella pipeline originale: le immagini MAD-Sim sono 800×800; la posa coarse (LoFTR) lavora a 400×400; il raffinamento della posa renderizza e confronta a 800×800; le feature EfficientNet-B4 lavorano a 224×224.

## 3. Splat — produce A (e B per le ablation), usano B e C

Output standard di `gaussian_splatting/train.py`:

```
splats/<run>/<classe>/
├── cfg_args
├── cameras.json
├── meta.json
└── point_cloud/iteration_<N>/point_cloud.ply     # N ∈ {3000, 7000, 15000, 30000}
```

Attenzione, nel `.ply` i valori **non** sono quelli "leggibili":

| Campo | Come è salvato | Valore reale |
|---|---|---|
| colore (`f_dc_*`) | coefficiente SH di grado 0 (gli splat sono addestrati con `--sh_degree 0`) | `RGB = 0.5 + 0.28209479 · f_dc` |
| opacità | logit | `sigmoid(opacity)`; per "spegnere" una Gaussiana: logit ≈ −20 (logit 0 = opacità 0.5) |
| scala | logaritmo | `exp(scale)` |
| rotazione | quaternione non normalizzato | normalizzare prima di usarlo |

## 4. Output di SplatPose sul test set — produce A (e B per le ablation), usano B, C, D

```
runs/<run>/<classe>/
├── meta.json                # include run, iterazione dello splat, k, n_views, seed
├── coarse_poses.npy         # (N, 4, 4) c2w Blender da LoFTR; riutilizzabili fra run con le stesse viste di training
├── est_poses.npy            # (N, 4, 4) c2w Blender equivalenti dopo k step di raffinamento
├── est_poses_k.npz          # opzionale: pose a step intermedi, chiavi "k25", "k100", "k175", "k300"
├── refs/<n:06d>.png         # render senza difetti alla posa stimata, 400×400; n = riga 0-based di test_index.csv, zero-padded a 6 cifre
├── anomaly_maps.npy         # (N, 224, 224) float16, mappe GREZZE (§5)
└── times.json               # ms per immagine: coarse, refinement, scoring
```

Tutto è **allineato riga per riga** a `results/test_index/<classe>.csv` (vedi sotto).

**Convenzione dei nomi dei render:** il numero è l'indice di riga **0-based** nel CSV (header escluso), formattato con sei cifre: `000000.png`, `000001.png`, …, `000012.png`. La stessa convenzione si applica ai file corrispondenti in `pose_cache/`.

### Indice del test set

Generato **una volta** da B con `io.build_test_index(mad_root, classe)` e committato in `results/test_index/<classe>.csv`.

| Colonna | Esempio |
|---|---|
| `id` | `Burrs/12.png` (identificativo stabile: `<defect_type>/<file>`) |
| `image_path` | `test/Burrs/12.png` (relativo alla cartella della classe in MAD-Sim) |
| `label` | `1` |
| `defect_type` | `Burrs` |
| `mask_path` | `ground_truth/Burrs/12_mask.png` (vuoto per `good`) |

Ordine: per tipo di difetto nell'ordine di `DEFECT_TYPES`, poi per numero nel nome del file. Non dipende dal sistema operativo.

## 5. Valutazione — implementata da B, usata da tutti

- Ogni metodo (SplatPose, single-stream, two-stream, DINOv2, CLIP...) salva mappe **grezze**: niente filtro, niente normalizzazione.
- `common.eval.evaluate(raw_maps, masks, defect_types)` applica a tutti lo stesso post-processing: **filtro gaussiano σ = 4**, come l'originale. Nessuna normalizzazione min-max: AUROC e AUPRO non ne hanno bisogno e userebbe statistiche del test set.
- **Score immagine = massimo della mappa.** La media dei top-k pixel (`score_mode="topk"`) è solo un'ablation.
- Metriche: Image AUROC, Pixel AUROC, AUPRO (implementazione originale di `aupro.py`), più `per_type`: per ogni tipo di difetto, metriche su immagini `good` + immagini di quel tipo (domande Q1 e Q2).
- Maschere GT di MAD: caricate con `io.load_mask(path)` (qualsiasi valore > 0 è difetto, resize nearest a 224).
- Risultati: una riga per esperimento con `eval.append_results(...)` in `results/<parte>/<esperimento>.csv`, colonne `class, setting, value, seed, image_auroc, pixel_auroc, aupro`.

**Regola:** nessun iperparametro (soglie, epoche, architettura della testa, quale checkpoint) si sceglie guardando il test set di MAD. La selezione si fa solo sulla validation sintetica.

## 6. Dataset sintetico — produce C, usa D

```
synthetic/<dataset>/<classe>/
├── meta.json                    # splat usato, parametri del generatore, seed
├── index.csv                    # una riga per vista
└── <edit_id>/
    ├── edit.json                # tipo, indici delle Gaussiane toccate, nuovi valori, seed
    └── <view_id>/
        ├── image.png            # render dello splat editato, 400×400
        ├── ref.png              # render dello splat pulito, STESSA posa
        ├── ref_jitter.png       # render dello splat pulito con piccolo errore di posa
        ├── mask.png             # maschera SOFT 8 bit (0 = sfondo, 255 = difetto)
        └── view.json            # c2w Blender della vista, rot_deg e trans del jitter
```

Colonne di `index.csv`: `sample_id, edit_id, view_id, defect_type, label, visible_pixels, split, seed`.

| Regola | Valore |
|---|---|
| Maschera | Render "Gaussiane editate in bianco, resto in nero". Per **Missing**: render delle Gaussiane rimosse *prima* dell'edit. Salvata soft con `io.save_soft_mask`, binarizzata a **0.5** da `io.load_mask(..., soft=True)`. |
| Difetto non visibile | Se a 224 ha meno di **10 pixel** (`io.MIN_DEFECT_PIXELS`, `io.is_visible_defect`) la vista diventa `defect_type = good`, `label = 0`. `visible_pixels` resta nel CSV. Sono esempi negativi utili. |
| Viste | Distribuite come le viste di test di MAD: riusare `generate_samples` di `prepare_lego_ad.py`. Nessuna immagine del test set di MAD si usa per generare dati. |
| Riferimento con errore di posa | Pre-calcolato da C con `poses.perturb_c2w` (proposta iniziale: fino a 2° di rotazione e 2 % della distanza camera-oggetto). Così il training della testa non richiede il rasterizzatore. |
| Edit riproducibili | `edit.json` basta a ricostruire lo splat editato e renderizzarlo da nuove viste. |
| **Split** | Train/validation **per `edit_id`**, 80/20, con `io.split_by_edit(edit_ids, 0.2, seed)`. Mai per vista: lo stesso difetto visto da un'altra angolazione è data leakage. |

## 7. Detector — produce D

```
detector/<esperimento>/
├── meta.json                    # dataset sintetico (con versione), backbone, input (single/two-stream), seed, epoche
├── checkpoint.pt
└── <classe>/anomaly_maps.npy    # (N, 224, 224) grezze, allineate a test_index.csv
```

Così le mappe della testa si valutano con la stessa `evaluate()` di SplatPose.
