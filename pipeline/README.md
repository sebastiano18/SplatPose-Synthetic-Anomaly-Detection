# pipeline/ — task B3

Ablation di SplatPose, con tutti gli artefatti del contratto (`docs/DATA_CONTRACT.md` §4). Training e run di default sono in `train_and_render.py` (A3/A4); qui si riusano i suoi splat e le sue pose coarse. Riprende da solo dopo una disconnessione: basta rilanciare lo stesso comando.

| File | Contenuto |
|---|---|
| `coarse.py` | posa coarse con LoFTR, caricato una volta sola |
| `refine.py` | raffinamento della posa; una sola ottimizzazione dà i risultati a più valori di `k` |
| `scoring.py` | mappa di anomalia grezza con EfficientNet-B4 |
| `run_splatpose.py` | una classe dall'inizio alla fine → `runs/<run>/<classe>/` |
| `ablation.py` | B3: iterazioni 3DGS e step di posa → `results/p1/ablation.csv` |

```bash
bash envs/setup_colab.sh        # una volta per runtime, serve la GPU

# ablation completa di una classe, dagli splat e dalle pose coarse di A4 (--limit 10 per una prova)
python -m pipeline.ablation --classes 03Mallard --run default_s0 \
    --splat_run a1_03mallard_30k_uint8_s0 --coarse_from a1_03mallard_30k_uint8_s0

# solo gli splat, a 3k, 7k, 15k e 30k
python train_and_render.py -c 02Unicorn -run_name default_s0 -only_train
```

`--splat_run` è la cartella da cui si legge lo splat, `--run` il nome base dei risultati: `default_s0`, `k100_s0`, `iters7k_s0`...

Stesse scelte di `train_and_render.py`, così i numeri si confrontano con `results/p1_reproduction.csv`: la posa e il render sono quelli **dopo** l'ultimo step, e la mappa si calcola dal render salvato a 400 px. Il valore iniziale casuale della posa qui ha un seed per immagine, quindi il risultato non cambia se il lavoro si interrompe.

I risultati parziali stanno in `runs/_work/` e si cancellano da soli a fine classe; resta solo `coarse.npz`, riusato da tutte le ablation.
