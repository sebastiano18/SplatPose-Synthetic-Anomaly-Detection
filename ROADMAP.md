# Roadmap — Pose-Agnostic Anomaly Detection with Gaussian Splatting

> **Progetto 2 · AML 2026-27** (TA: Silvio Chito) — *From Detection to Synthetic Defect Generation*
> Paper di riferimento: *SplatPose & Detect* (Kruse et al., CVPRW 2024) · Consegna: codice PyTorch + notebook/script + report.
> Team: Federico (A) · Marco (B) · Sebastiano (C) · Gabriele (D) · Inizio **gio 3 dic 2026** · Consegna target **mer 6 gen 2027** · Deadline massima **mer 13 gen 2027**

---

## 1. Cosa chiede la consegna

| Parte | Richiesta | Output nel report |
|---|---|---|
| **P1 — Riproduzione** (obbligatoria) | SplatPose su 3–5 classi MAD-Sim con i default; ablation su **n° viste di training**, **iterazioni GS**, **step di pose refinement** (≥ 3 valori ciascuna); Image + Pixel AUROC; tante visualizzazioni (immagine · render · mappa) | Tab. 1 della consegna + esempi qualitativi + commento |
| **P2 — Editing dello splat** (obbligatoria) | Operazioni di editing che riproducono i 3 difetti MAD: **Stains** (colore), **Missing** (opacità → 0), **Burrs** (nuove Gaussiane); maschere GT renderizzate; dataset sintetico in formato MAD | Analisi **qualitativa approfondita**: quali difetti sono convincenti e quali no |
| **P3 — Detector da difetti sintetici** (obbligatoria) | Testa leggera su EfficientNet-B4 congelata, **single-stream** (solo immagine) vs **two-stream** (immagine + render + differenza), addestrata **solo su sintetico**, valutata sul test set reale di MAD-Sim | Tab. 2 della consegna + risposte alle 4 domande (§5) |
| **Estensione** (≥ 1) | Una tra: pose stimate (COLMAP/VGGT/MASt3R), **DINOv2**, MAD-Real, CLIP, idea propria (da concordare con il TA) | Domanda della consegna + esperimenti |

**Classi scelte:** `02Unicorn`, `03Mallard`, `07Owl`, `16Cat` (le stesse della tabella d'esempio della consegna, così abbiamo già i numeri del paper per il confronto).

**Regola d'oro:** il test set di MAD serve **solo** per valutare. Ogni dato usato per addestrare viene dalle immagini di training o dallo splat.

---

## 2. Ruoli

Le tre parti hanno una dipendenza sola: P2 e P3 hanno bisogno di **uno splat addestrato** e (P3) dei **render di riferimento sul test set**. Una volta prodotto il primo splat (fine S1), le parti procedono in parallelo.

| Ruolo | Persona | Responsabilità | Cartelle | Sezione report |
|---|---|---|---|---|
| **A — Pipeline SplatPose & infra** | **Federico** | Ambiente Colab/WSL2, salvataggi su Drive, riproduzione default sulle 4 classi, **produce gli artefatti condivisi** (splat, pose, render di riferimento, mappe). Estensione 1 (stretch) | `envs/`, `scripts/`, `notebooks/00-01_*` | Metodo SplatPose, setup, riproduzione |
| **B — Ablation, visualizzazione & estensione DINOv2** | **Marco** | Dataset e preparazione, tool di visualizzazione e metriche per tutti, le 3 ablation di P1, estensione DINOv2. **Coordina il report** | `analysis/`, `extensions/dinov2/`, `report/` | Ablation P1, estensione |
| **C — Editing dello splat (P2)** | **Sebastiano** | Operazioni Stains/Missing/Burrs, rendering delle maschere, generatore del dataset sintetico, galleria qualitativa; prepara i dataset per gli esperimenti di P3 | `editing/` | P2 completa |
| **D — Detector appreso (P3)** | **Gabriele** | Teste single/two-stream, training, valutazione su MAD reale, esperimenti per le 4 domande | `detector/` | P3 completa |

Ogni ruolo possiede cartelle diverse → pochi conflitti di merge. I formati di scambio fra ruoli sono fissati in [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md): **si concordano il primo giorno e poi non si cambiano senza avvisare**.

---

## 3. Timeline

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    axisFormat  %d %b
    title Progetto SplatPose — 5 settimane + 1 di buffer

    section A · Pipeline
    A1 Ambiente Colab + WSL2 (CRITICO)        :crit, a1, 2026-12-03, 4d
    A2 Primo splat 02Unicorn su Drive         :crit, a2, after a1, 1d
    A3 Salvataggio artefatti (contratto)      :a3, 2026-12-07, 3d
    A4 Default sulle 4 classi                 :a4, 2026-12-10, 6d
    A5 Estensione 1 VGGT/MASt3R (stretch)     :a5, 2026-12-17, 10d
    A6 Pulizia codice + notebook finali       :a6, 2026-12-31, 5d

    section B · Ablation + DINOv2
    B1 Download MAD-Sim + preparazione        :b1, 2026-12-03, 3d
    B2 Tool visualizzazione + metriche        :b2, 2026-12-04, 5d
    B3 Ablation iterazioni + step posa        :b3, 2026-12-10, 6d
    B4 Ablation n. viste                      :b4, 2026-12-14, 6d
    B5 DINOv2 nel confronto fisso             :b5, 2026-12-21, 5d
    B6 DINOv2 nella testa (con D)             :b6, 2026-12-26, 5d

    section C · Editing (P2)
    C1 Studio GaussianModel + ops su tensori  :c1, 2026-12-03, 5d
    C2 Stains/Missing/Burrs + maschere        :c2, 2026-12-08, 6d
    C3 Generatore dataset sintetico v1        :c3, 2026-12-12, 5d
    C4 Dataset 4 classi + realismo + galleria :c4, 2026-12-17, 7d
    C5 Dataset per le 4 domande di P3         :c5, 2026-12-22, 5d

    section D · Detector (P3)
    D1 Testa + training su dati segnaposto    :d1, 2026-12-03, 7d
    D2 Training su sintetico v1 (Unicorn)     :d2, 2026-12-14, 4d
    D3 Single vs two-stream su 4 classi       :d3, 2026-12-17, 7d
    D4 Esperimenti 4 domande                  :d4, 2026-12-24, 7d

    section Milestone
    M1 Pipeline end-to-end + primo splat      :milestone, m1, 2026-12-09, 0d
    M2 Default 4 classi + dataset sint. v1    :milestone, m2, 2026-12-16, 0d
    M3 Tab. 1 e Tab. 2 complete               :milestone, m3, 2026-12-23, 0d
    M4 Esperimenti finiti + bozza report      :milestone, m4, 2026-12-30, 0d
    M5 CONSEGNA                               :milestone, m5, 2027-01-06, 0d

    section Report
    Bozza (ognuno la sua sezione)             :r1, 2026-12-21, 10d
    Revisione finale                          :r2, 2026-12-31, 6d
    Buffer / deadline                         :buf, 2027-01-07, 7d
```

| Sett. | Date | Milestone a fine settimana (definizione di "fatto") |
|---|---|---|
| **S1** | 3 – 9 dic | **M1** — SplatPose gira end-to-end su 02Unicorn; splat condiviso su Drive; contratto dati concordato |
| **S2** | 10 – 16 dic | **M2** — default sulle 4 classi con artefatti salvati; 3 operazioni di editing funzionanti; prima testa addestrata su sintetico |
| **S3** | 17 – 23 dic | **M3** — Tab. 1 (riproduzione + ablation) e Tab. 2 (single vs two-stream) complete |
| **S4** | 24 – 30 dic *(feste)* | **M4** — 4 domande di P3 + estensione fatte; bozza completa del report |
| **S5** | 31 dic – 6 gen *(feste)* | **M5** — report rivisto, notebook di riproduzione, consegna |
| S6 | 7 – 13 gen | Buffer |

**Principio guida:** tutto quello che serve per Tab. 1 e Tab. 2 si chiude entro il 23 dic. Durante le feste restano esperimenti "a domanda" (corti, lanciabili da Colab) e scrittura.

---

## 4. Backlog (→ una GitHub Issue per riga)

### A — Pipeline SplatPose & infra
| ID | Task | Sett. | Dipende da | Note |
|---|---|---|---|---|
| A1 | **Ambiente moderno**: Python 3.10+/PyTorch 2.x; `git submodule update --init --recursive`; compilare `diff-gaussian-rasterization` e `simple-knn` su **Colab T4** e su **WSL2**; nuovo `envs/requirements.txt` + `notebooks/00_setup_colab.ipynb` | S1 | — | **Bloccante.** L'env originale (Py 3.7, PyTorch 1.12) non gira su Colab né compila per GPU recenti. Il codice è testato solo su Linux: su Windows usare WSL2. |
| A2 | Primo splat di 02Unicorn (30k iter) **caricato su Drive** | S1 | A1, B1 | Sblocca C e D. |
| A3 | Rendere i percorsi argomenti CLI (`pose_estimation.py` usa sempre `MAD-Sim/`), caricare LoFTR **una volta** (oggi viene ricaricato per ogni immagine), **salvare gli artefatti** del contratto (pose coarse, pose finali, render di riferimento, mappe, metriche) e ripartire da dove si era interrotto | S1–S2 | A1 | Colab si disconnette: ogni step deve essere riprendibile. |
| A4 | Run default sulle 4 classi → Tab. 1 (parte alta) | S2 | A3 | Ogni membro può lanciarne una sul proprio Colab: 4 GPU in parallelo. |
| A5 | *(Stretch)* Estensione 1: pose di training da VGGT/MASt3R/COLMAP → splat → stesse metriche | S3–S4 | A4 | Solo se M3 è in orario. |
| A6 | Pulizia, README di riproduzione, notebook finali | S5 | — | |

### B — Ablation, visualizzazione & DINOv2
| ID | Task | Sett. | Dipende da | Note |
|---|---|---|---|---|
| B1 | Scaricare **MAD-Sim** (repo PAD) e checkpoint LoFTR; caricarli **una volta** sul Drive condiviso; `prepare_lego_ad.py` e `prepare_subset_lego_ad.py` (sostituire `os.symlink` con copia se serve) | S1 (giorni 1–2) | — | Evita i limiti di quota di Google Drive. |
| B2 | `analysis/visualize.py`: griglia immagine · render · mappa · GT; `analysis/metrics.py`: Image/Pixel AUROC (+ AUPRO) da artefatti salvati; tabella LaTeX automatica | S1 | — | Lo usano **tutti**: va fatto presto. Solo CPU. |
| B3 | Ablation **iterazioni GS** {3k, 7k, 15k, 30k} e **step di posa** {25, 100, 175, 300} | S2 | A3 | **Trucchi per risparmiare GPU:** un solo training salva i checkpoint a 3k/7k/15k/30k; una sola ottimizzazione da 300 step salva la posa a 25/100/175/300. Le pose coarse (LoFTR) si calcolano una volta e si riusano. |
| B4 | Ablation **viste di training** {42, 105, 210} (20/50/100 %) | S2–S3 | A3 | Unica ablation che richiede nuovi training (3 × 4 classi). |
| B5 | **Estensione 2**: DINOv2 ViT-S/14 nel confronto fisso → robustezza a errori di render/posa? | S3 | A4 | Lavora sugli artefatti salvati: nessun nuovo rendering. |
| B6 | DINOv2 come backbone della testa di P3 (con D) → aiuta il transfer sintetico → reale? | S4 | D3 | |

### C — Editing dello splat (P2)
| ID | Task | Sett. | Dipende da | Note |
|---|---|---|---|---|
| C1 | Studiare `GaussianModel` (posizione, scala, rotazione, opacità, colore come tensori) e `render(..., override_color=...)`; scrivere `editing/ops.py` con selezione di Gaussiane vicine sulla superficie (k-NN) | S1 | — | Si sviluppa e testa anche prima di avere lo splat vero. |
| C2 | **Stains** (cambio colore di un gruppo vicino), **Missing** (opacità 0 su un gruppo più grande), **Burrs** (nuove Gaussiane che sporgono lungo la normale); **maschere GT**: Gaussiane editate in bianco e le altre in nero; per Missing, render delle rimosse *prima* dell'edit | S2 | A2 | |
| C3 | `editing/generate_dataset.py`: per ogni classe N versioni editate × V viste → immagine editata, render pulito alla stessa vista, maschera, metadati | S2 | C2 | Formato nel contratto. |
| C4 | Dataset per le 4 classi; miglioramento del realismo; **galleria qualitativa** (cosa sembra vero e cosa no) | S3 | C3, A4 | Il realismo è il cuore della P2. |
| C5 | Varianti per P3: un dataset per tipo di difetto, leave-one-type-out, dimensioni crescenti | S3–S4 | C4 | Serve alle domande Q1–Q3. |

### D — Detector appreso (P3)
| ID | Task | Sett. | Dipende da | Note |
|---|---|---|---|---|
| D1 | `detector/`: feature EfficientNet-B4 **congelata** (la stessa di SplatPose, `ModelHelper` in `utils_pose_est.py`), testa leggera (poche conv), loss BCE/focal + dice, loop di training. Sviluppo su **difetti 2D segnaposto** (stile CutPaste sulle immagini di train) finché non arriva il sintetico | S1–S2 | — | I difetti 2D segnaposto diventano anche un **confronto in più** nel report: difetti 2D incollati vs difetti 3D dallo splat. |
| D2 | Primo training su sintetico v1 di Unicorn, valutazione sul test reale con i render di A | S2 | C3, A4 | |
| D3 | **Single-stream vs two-stream** sulle 4 classi → Tab. 2 | S3 | D2, C4 | Augmentation consigliata: piccole perturbazioni di posa del render in training, così la testa impara a ignorare i disallineamenti. |
| D4 | Le 4 domande (§5) | S4 | D3, C5 | |

---

## 5. Esperimenti della Parte 3

| Domanda della consegna | Esperimento | Chi |
|---|---|---|
| Q1 — Quali tipi sintetici aiutano e quali non si trasferiscono? | Training su solo Stains / solo Missing / solo Burrs / tutti → metriche **per tipo di difetto reale** | D (dati: C) |
| Q2 — Come si comporta su tipi mai visti? | Leave-one-type-out | D (dati: C) |
| Q3 — Quante immagini sintetiche servono? | Curva con N ∈ {100, 300, 1000, 3000} per oggetto | D |
| Q4 — Si trasferisce fra oggetti? | Training su 3 oggetti, test sul 4° (e 1 → 1) | D |

Score a livello immagine: massimo della mappa (provare anche la media dei top-k pixel).

---

## 6. Parallelizzazione del calcolo

- Tutto entra in una **T4 di Colab gratuita**: **ogni membro usa il proprio account** → 4 GPU in parallelo. In alternativa WSL2 con GPU NVIDIA locale.
- **Un oggetto alla volta**, salvando subito su Drive splat, pose, render e metriche: una disconnessione non deve mai costare più dello step corrente.
- Run default delle 4 classi (A4): ognuno ne lancia una.
- Ablation (B3/B4): divise per classe tra B e chi è libero in quel momento.
- Nella repo vanno solo codice e metriche (CSV/JSON). Splat, immagini e dataset sintetici stanno sul **Drive condiviso**.

---

## 7. Organizzazione

- **Riunioni:** lunedì 30' (planning) + giovedì 15' (standup). Il resto in chat.
- **Board:** GitHub Projects con *Backlog → In corso → In review → Fatto*; una issue per ogni ID del §4, label `ws:A` … `ws:D` e milestone M1–M5.
- **Git:** vedi [`CONTRIBUTING.md`](CONTRIBUTING.md). `main` protetto, un branch per issue, PR con almeno 1 review.
- **Report:** Overleaf, coordinato da B; ognuno scrive la sezione della sua parte. Le figure si generano dagli script, non a mano.
- **Decisioni:** annotate nel decision log in fondo a questo file.

---

## 8. Rischi e mitigazioni

| Rischio | Impatto | Mitigazione |
|---|---|---|
| A1 (ambiente) si blocca | Blocca tutti | Priorità assoluta nei primi 3 giorni. Se il 6 dic non compila, **B aiuta A**. C e D intanto lavorano su parti che non richiedono il rasterizzatore (C1 sui tensori, D1 su difetti 2D). |
| Quota di download di Google Drive | Ritardo S1 | B1 scarica una volta e condivide. |
| Disconnessioni di Colab | Lavoro perso | Salvataggio per step e ripresa automatica (A3). |
| Difetti sintetici poco realistici | P3 peggiore di SplatPose | **Non è un fallimento**: la consegna chiede di capire *se* funzionano. Un risultato negativo ben spiegato vale. |
| Gap di dominio render → foto reale | Testa che non trasferisce | Two-stream, perturbazioni di posa, eventualmente compositing del difetto sull'immagine di training reale. |
| Feste di Natale | Meno capacità S4–S5 | Tab. 1 e Tab. 2 chiuse entro il 23 dic. |
| Estensione troppo ambiziosa | Sfora la deadline | DINOv2 (B5/B6) è l'estensione principale perché riusa tutto; VGGT/MASt3R (A5) solo come stretch. |

### Fast track
Se M1 arriva entro sab 6 dic: M3 → 18 dic, consegna possibile attorno al **30 dic**.

---

## 9. Checklist di kickoff (giorni 1–2)

- [x] Assegnare i nomi ai ruoli A/B/C/D (§2) — sorteggio del 2 dic
- [ ] Aggiungere tutti come collaborator della repo, proteggere `main`
- [ ] Creare GitHub Project + issue dal §4 + milestone M1–M5
- [ ] Drive condiviso con la struttura di `docs/DATA_CONTRACT.md`, Overleaf
- [ ] Ognuno verifica di avere accesso a Colab (o GPU NVIDIA + WSL2)
- [ ] Tutti leggono il paper e la consegna; ognuno legge i paper legati alla sua parte (A/B: 3DGS, PAD; C: 3DGS; D: PatchCore, CutPaste, DRAEM)
- [x] Rivedere e approvare insieme `docs/DATA_CONTRACT.md` (v1, implementato in `common/`)

---

## 10. Decision log

| Data | Decisione | Motivazione |
|---|---|---|
| 2026-12-02 | Ruoli sorteggiati: A Federico, B Marco, C Sebastiano, D Gabriele | Assegnazione casuale |
| 2026-12-02 | Classi: Unicorn, Mallard, Owl, Cat | Le stesse della tabella d'esempio della consegna |
| 2026-12-02 | Estensione principale: DINOv2; VGGT/MASt3R come stretch | DINOv2 riusa gli artefatti già salvati ed è richiesto sia nel confronto fisso sia nella testa |
| 2026-12-02 | Contratto dati v1 approvato: pose c2w Blender, salvataggio 400 / valutazione 224, maschere soft con soglia 0.5 e minimo 50 px, ref con jitter pre-calcolato, mappe grezze + evaluate() unica, score = max, split 80/20 per edit_id | Evitare bug silenziosi fra i workstream e rendere equo il confronto della Tab. 2 |
| 2026-12-08 | Soglia minima di visibilità dei difetti sintetici ridotta da 50 a **10 px** a 224 | Nelle maschere GT di MAD-Sim circa metà dei Burrs e degli Stains ha meno di 50 px (mediana Stains 19–51 px; tutte le 58 macchie di Cat sotto i 50). Con una soglia di 50 px, difetti reali piccoli verrebbero etichettati come `good` e la testa imparerebbe a ignorarli |
| 2026-12-19 | Nomi dei render di riferimento fissati a sei cifre: `refs/<row_index:06d>.png`, indice 0-based del CSV | Ordinamento stabile e contratto univoco fra produttori e consumatori |
