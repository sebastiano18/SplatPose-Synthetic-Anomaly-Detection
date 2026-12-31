# analysis/ — owner: B

Metriche, figure e tabelle LaTeX a partire dagli artefatti salvati (`docs/DATA_CONTRACT.md` §4–5). Funziona con qualsiasi metodo che salvi `anomaly_maps.npy` grezze allineate a `results/test_index/<classe>.csv`: run di SplatPose, teste di D, DINOv2. Solo CPU.

| File | Cosa fa |
|---|---|
| `metrics.py` | Valuta le mappe con `common.eval.evaluate()` e scrive una riga per classe in `results/...csv` (+ `_per_type.csv` per Q1/Q2). Rilanciare lo stesso esperimento sostituisce la riga, non la duplica. |
| `visualize.py` | Griglia immagine · render · mappa · GT (casi peggiori, migliori o casuali per tipo di difetto) e istogramma degli score per tipo. |
| `tables.py` | Tab. 1 e Tab. 2 della consegna in LaTeX (`booktabs`), con i numeri del paper [3]. Più seed vengono mediati. |

Verifica sui dati reali: `notebooks/02_eval_check.ipynb`.

## Uso (Colab, `SPLATPOSE_ROOT` impostato, dalla cartella della repo)

```bash
# metriche di un run (i percorsi relativi sono dentro SPLATPOSE_ROOT; {cls} = classe)
python -m analysis.metrics --maps "runs/default/{cls}/anomaly_maps.npy" \
    --out results/p1/reproduction.csv --setting default

# ablation: un comando per valore
python -m analysis.metrics --maps "runs/gs3k/{cls}/anomaly_maps.npy" \
    --out results/p1/ablation.csv --setting gs_iters --value 3000

# figure dei casi peggiori in report/figures/
python -m analysis.visualize --run_dir "runs/default/{cls}" --mode worst

# tabelle
python -m analysis.tables table1                      # legge results/p1_reproduction.csv e results/p1/ablation.csv
python -m analysis.tables table2 --method "SplatPose (ours)" results/p1_reproduction.csv \
    --method "Image only" results/p3/single.csv --method "Image + ref." results/p3/two.csv
```

Da Python (notebook): `visualize.plot_run(classe, maps_path, mad_root, refs_dir, per_type=2, mode="worst")`.

## Convenzioni dei CSV

- `results/p1_reproduction.csv`: una riga per classe (`setting = default` oppure il nome della run ufficiale `a1_*`).
- `results/p1/ablation.csv`: `setting` ∈ `views`, `gs_iters`, `pose_steps`; `value` = valore provato (`210`, `3000`, `175`...). Il default (210 / 30000 / 175) è marcato nella tabella.
- `results/p3/<metodo>.csv`: `setting = default`, un file per colonna della Tab. 2.
- `refs/<n:06d>.png`: `n` = riga del test index (0-based), ad es. `000012.png`; si leggono anche i nomi senza zeri.
