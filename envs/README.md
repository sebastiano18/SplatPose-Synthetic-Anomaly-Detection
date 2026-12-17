# envs/ — owner: A

Ambiente moderno (Python 3.10+, PyTorch 2.x) per Colab T4 e WSL2.
Vedi task A1 in ROADMAP.md.

## Setup di simple-knn

Il submodule ufficiale `simple-knn` richiede una piccola correzione CUDA:
l'inclusione di `<float.h>` per la definizione di `FLT_MAX`.

La correzione è mantenuta come patch nel repository principale, senza
modificare il repository upstream di Inria.

Dopo aver clonato il progetto, inizializzare i submodule e applicare la patch:

```bash
git submodule update --init --recursive
./scripts/apply_simple_knn_patch.sh
```

Eseguire lo script prima di installare `simple-knn` nell'ambiente Python.
Lo script è idempotente: può essere eseguito più volte senza duplicare
la correzione.

Per installare il submodule nell'ambiente:

```bash
pip install --no-build-isolation ./submodules/simple-knn
```
