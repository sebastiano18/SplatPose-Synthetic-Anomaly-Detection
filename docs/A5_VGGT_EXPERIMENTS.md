# A5 — Esperimenti esplorativi con VGGT

**Responsabile:** Federico (ruolo A)
**Data:** dicembre 2026
**Stato:** esplorazione sperimentale completata; integrazione nella pipeline principale non realizzata.

## 1. Obiettivo

L'attività A5, indicata nella roadmap come *stretch goal*, prevedeva di esplorare una possibile alternativa alla stima delle pose utilizzata dalla pipeline SplatPose.

L'obiettivo era verificare se fosse possibile utilizzare VGGT per stimare le pose delle immagini MAD-Sim, generare successivamente uno splat e valutare il risultato con le stesse metriche utilizzate nella pipeline originale.

La sequenza prevista era:

1. Inferenza delle pose tramite VGGT.
2. Conversione delle pose nel formato richiesto da SplatPose.
3. Allineamento delle pose stimate.
4. Utilizzo delle pose per il training di Gaussian Splatting.
5. Valutazione con le metriche della pipeline originale.

L'attività aveva carattere esplorativo e non costituiva un requisito obbligatorio per il completamento della pipeline A1–A4.

## 2. Ambiente sperimentale

Gli esperimenti sono stati eseguiti localmente in WSL2 su una GPU NVIDIA RTX 5070 Ti.

Configurazione verificata:

| Componente | Configurazione |
|---|---|
| Sistema | WSL2, Ubuntu 22.04 |
| GPU | NVIDIA GeForce RTX 5070 Ti |
| VRAM | circa 15.89 GiB |
| PyTorch | 2.7.0+cu128 |
| CUDA | 12.8 |
| Compute capability | 12.0 |
| Ambiente Python | `.venv-vggt` |
| Modello | VGGT-1B |
| Repository VGGT | `tools/vggt` |
| Pesi | `facebook/VGGT-1B` |

È stato creato un ambiente virtuale separato (`.venv-vggt`) per evitare modifiche all'ambiente `.venv` utilizzato dalla pipeline SplatPose.

Il modello è stato caricato dai pesi già presenti nella cache Hugging Face, utilizzando la modalità offline (`local_files_only=True`).

Il caricamento locale del modello e l'inferenza GPU sono stati verificati con successo.

## 3. Dataset e ground truth

Gli esperimenti sono stati condotti sulla sequenza di 210 immagini di training della classe `02Unicorn`.

Le immagini sono state lette da:

`$SPLATPOSE_ROOT/data/MAD-Sim_3dgs/02Unicorn/train/`

Le pose di riferimento sono state ricavate da:

`$SPLATPOSE_ROOT/data/MAD-Sim_3dgs/02Unicorn/transforms_train.json`

È stato verificato che:

- il file `transforms_train.json` contiene 210 frame;
- gli indici dei frame corrispondono ai nomi delle immagini `train_000.png`–`train_209.png`;
- le pose ground truth sono matrici 4×4 camera-to-world nel sistema di coordinate Blender.

La ground truth è stata utilizzata per valutare l'allineamento e l'accuratezza delle pose stimate, non per addestrare VGGT.

## 4. Inferenza su finestre sovrapposte

La prima strategia ha suddiviso la sequenza in finestre temporali sovrapposte di 40 immagini.

Sono state elaborate sette finestre:

| Finestra | Intervallo | Numero immagini |
|---|---:|---:|
| 1 | 000–039 | 40 |
| 2 | 030–069 | 40 |
| 3 | 060–099 | 40 |
| 4 | 090–129 | 40 |
| 5 | 120–159 | 40 |
| 6 | 150–189 | 40 |
| 7 | 180–209 | 30 |

Tutte le inferenze sono state completate senza errori.

Per ogni finestra sono stati salvati gli output principali:

- `extrinsic_w2c_opencv.npy`
- `intrinsic_opencv.npy`
- `original_coords.npy`
- `image_order.json`

Le finestre sovrapposte permettono di stimare trasformazioni di allineamento tra sistemi di coordinate locali differenti.

## 5. Conversione e allineamento delle pose

Gli output di VGGT utilizzano pose extrinsic nel formato world-to-camera (W2C), con convenzione OpenCV.

Per confrontarli con le pose ground truth del progetto è stata applicata la seguente conversione:

1. Inversione della matrice W2C per ottenere la trasformazione camera-to-world (C2W) in convenzione OpenCV.
2. Conversione delle coordinate OpenCV in coordinate Blender tramite la matrice:

   `diag(1, -1, -1, 1)`

3. Allineamento delle finestre mediante trasformazioni di similarità Sim(3).
4. Ottimizzazione globale delle trasformazioni per rendere coerenti le pose nelle regioni di sovrapposizione.
5. Ricostruzione della traiettoria globale eliminando le pose duplicate nelle sovrapposizioni.

La conversione è stata mantenuta coerente con quella utilizzata negli script di valutazione e allineamento degli esperimenti.

## 6. Allineamento globale: risultati

Le prime finestre mostrano una coerenza relativa migliore rispetto all'ultima sovrapposizione, ma la valutazione globale evidenzia comunque errori significativi anche al di fuori della regione finale.

Residui tra finestre dopo l'ottimizzazione:

| Coppia finestre | Errore traslazione medio | Errore traslazione massimo | Errore rotazione medio |
|---|---:|---:|---:|
| 001–002 | 0.014486 | 0.036115 | 1.91° |
| 002–003 | 0.013226 | 0.033794 | 1.38° |
| 003–004 | 0.009956 | 0.019518 | 0.93° |
| 004–005 | 0.010751 | 0.030155 | 1.14° |
| 005–006 | 0.017291 | 0.060527 | 2.25° |
| 006–007 | **0.088137** | **0.239513** | **17.82°** |

La coppia 006–007 presenta residui significativamente maggiori rispetto alle precedenti.

Dopo l'allineamento della traiettoria globale alla ground truth, utilizzando le prime 20 pose:

| Intervallo | Errore traslazione medio | Errore traslazione mediano | Errore traslazione massimo |
|---|---:|---:|---:|
| Prime 20 pose (fit) | 0.041883 | — | — |
| Restanti 190 pose (validazione) | 0.255627 | 0.177264 | 2.00648 |

L'errore rotazionale medio sulle 190 pose di validazione è stato di circa 4.47°, con massimo di 40.65°.

Il risultato indica che un allineamento globale delle finestre non è sufficiente a garantire una traiettoria stabile sull'intera sequenza.

## 7. Analisi delle finestre critiche

Per approfondire l'instabilità sono state eseguite inferenze isolate su segmenti della sequenza.

### 7.1 Segmenti isolati

Sono stati analizzati tre segmenti:

| Segmento | Intervallo | Immagini |
|---|---:|---:|
| A | 170–179 | 10 |
| B | 180–189 | 10 |
| C | 195–209 | 15 |

Per ogni segmento sono state utilizzate le prime cinque pose per l'allineamento Sim(3) e le restanti per la validazione.

Risultati:

| Segmento | Errore traslazione medio in validazione | Errore traslazione massimo | Errore rotazione medio |
|---|---:|---:|---:|
| A | 0.237372 | 0.429069 | 6.67° |
| B | 1.065701 | 2.437355 | 23.90° |
| C | 0.892692 | 1.534378 | 69.87° |

Il segmento A presenta un errore relativamente contenuto, mentre i segmenti B e C mostrano una progressiva perdita di accuratezza.

In particolare, il segmento C presenta un errore rotazionale molto elevato.

### 7.2 Analisi delle transizioni

Sono state effettuate ulteriori inferenze su finestre di dieci immagini in corrispondenza di due transizioni della traiettoria ground truth:

- transizione 179→180;
- transizione 194→195.

Anche in questo caso sono state utilizzate cinque pose per il fit e cinque per la validazione.

Risultati:

| Finestra | Intervallo | Errore traslazione medio in validazione | Errore rotazione medio in validazione |
|---|---:|---:|---:|
| `boundary_179_180` | 175–184 | 0.177481 | 5.37° |
| `boundary_194_195` | 190–199 | 4.939831 | 140.26° |

La finestra 175–184 attraversa la transizione 179→180 senza evidenziare un collasso significativo.

La finestra 190–199, invece, presenta un errore molto elevato nella validazione successiva alla transizione 194→195.

Questi risultati distinguono due fenomeni:

- instabilità progressiva nelle pose successive al frame 180;
- collasso particolarmente marcato nella regione successiva al frame 195.

La coincidenza tra il peggioramento e la transizione 194→195 è un'evidenza sperimentale, ma non dimostra da sola una relazione causale.

## 8. Test con finestre più piccole

È stata verificata anche una configurazione con finestre di 20 immagini, per valutare se una riduzione del numero di immagini in input potesse migliorare la stabilità.

Sono state testate:

| Finestra | Intervallo | Tempo inferenza | Picco VRAM |
|---|---:|---:|---:|
| `window_008` | 180–199 | 4.79 s | 9.67 GiB |
| `window_009` | 190–209 | 5.52 s | 9.67 GiB |

La riduzione della dimensione della finestra non ha risolto l'instabilità osservata nella parte finale della sequenza.

Questo risultato suggerisce che il problema non dipende esclusivamente dalla dimensione delle finestre.

## 9. Interpretazione dei risultati

Gli esperimenti dimostrano che:

- VGGT è stato installato e utilizzato correttamente sulla GPU locale.
- L'inferenza su finestre della sequenza MAD-Sim è stata completata.
- Gli output possono essere convertiti nel sistema di coordinate utilizzato dal progetto.
- Le finestre possono essere allineate mediante trasformazioni Sim(3).
- Le prime sei finestre mostrano una coerenza relativamente buona.
- La parte finale della sequenza presenta instabilità significative, non risolte dalla riduzione della dimensione delle finestre.
- L'ottimizzazione globale non è stata sufficiente a produrre una traiettoria affidabile su tutti i 210 frame.

Non è quindi possibile considerare dimostrata una sostituzione affidabile della stima delle pose originale con VGGT per questa sequenza.

Non è stato completato un nuovo ciclo end-to-end di Gaussian Splatting e anomaly detection utilizzando le pose VGGT.

## 10. Conclusione e decisione

L'attività A5 ha prodotto una valutazione sperimentale concreta di VGGT sul dataset MAD-Sim.

Sono stati verificati l'ambiente, l'inferenza, la conversione delle pose, l'allineamento locale e globale e il comportamento nei segmenti critici della sequenza.

I risultati hanno evidenziato limiti sufficientemente importanti da sconsigliare l'integrazione di questa soluzione nella pipeline principale senza ulteriori sviluppi.

Considerato che A5 è indicata nella roadmap come attività *stretch*, si conclude l'esplorazione senza estendere ulteriormente gli esperimenti.

La pipeline principale continua quindi a utilizzare la stima delle pose originale.

**Esito A5:** esplorazione sperimentale completata; alternativa VGGT non integrata nella pipeline.

## 11. Riproducibilità e artefatti

Gli esperimenti sono stati eseguiti nell'ambiente locale WSL2.

Repository VGGT:

`tools/vggt`

Ambiente Python isolato:

`.venv-vggt`

Directory degli output:

`$SPLATPOSE_ROOT/vggt_a5/`

Le directory principali utilizzate sono:

- `window_size_test_20/`
- `joint_global_alignment_210/`
- `transition_isolation/`
- `transition_isolation_evaluation/`
- `transition_boundary_test/`
- `transition_boundary_evaluation/`

Gli script sperimentali sono stati mantenuti separati dalla pipeline principale.

Prima di considerarli artefatti riproducibili del repository, è necessario completare la revisione e selezionare quali script e configurazioni includere nel versionamento.

I pesi del modello VGGT non vengono inclusi nel repository: sono recuperabili tramite Hugging Face e sono stati utilizzati localmente dalla cache.
