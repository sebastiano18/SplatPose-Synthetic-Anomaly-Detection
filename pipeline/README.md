# pipeline/ — task B3 (copre anche gran parte di A3)

SplatPose sul test set, con tutti gli artefatti del contratto (`docs/DATA_CONTRACT.md` §4). Riprende da solo dopo una disconnessione: basta rilanciare lo stesso comando.

| File | Contenuto |
|---|---|
| `coarse.py` | posa coarse con LoFTR, caricato una volta sola |
| `refine.py` | raffinamento della posa; una sola ottimizzazione dà i risultati a più valori di `k` |
| `scoring.py` | mappa di anomalia grezza con EfficientNet-B4 |
| `run_splatpose.py` | una classe dall'inizio alla fine → `runs/<run>/<classe>/` |
| `ablation.py` | B3: iterazioni 3DGS e step di posa → `results/p1/ablation.csv` |

```bash
bash envs/setup_colab.sh                                              # una volta per runtime, serve la GPU
python train_and_render.py -c 02Unicorn -run_name default_s0 -only_train 1   # splat a 3k, 7k, 15k, 30k
python -m pipeline.run_splatpose --classes 02Unicorn                  # run di default (A4)
python -m pipeline.ablation --classes 02Unicorn --limit 10            # prova e misura dei tempi
python -m pipeline.ablation --classes 02Unicorn                       # ablation completa
```

Differenze volute rispetto al codice originale:

- il valore iniziale casuale della posa ha un seed per immagine: il risultato non cambia se il lavoro si interrompe;
- il render viene limitato a [0, 1] prima della conversione a 8 bit;
- mappe grezze, valutate da `common.eval` (contratto §5).

I risultati parziali stanno in `runs/_work/` e si cancellano da soli a fine classe; resta solo `coarse.npz`, riusato da tutte le ablation.
