# results/p3/ — Parte 3 (detector)

Copia dei CSV prodotti da `notebooks/04_detector.ipynb` su Colab (cartella `results/p3` del Drive), usati nel report.
Seed 0 per le teste; le righe di SplatPose vengono dai run `a1_*` di A. Metriche in [0, 1].

| File | Sezione | Contenuto |
|---|---|---|
| `tab2.csv` | §5 | Tab. 2: SplatPose, single-stream, two-stream (sintetico v3 e versioni precedenti), baseline 2D; righe `setting@<tipo>` = `good` + quel tipo |
| `q1_types.csv` | §7 | Q1: training su un solo tipo sintetico |
| `q2_leave_one_out.csv` | §7 | Q2: training senza un tipo |
| `q3_size.csv` | §7 | Q3: 100 / 300 / 1000 / 3000 viste sintetiche |
| `q4_cross_object.csv` | §7 | Q4: training su un oggetto (o sugli altri tre), test su ciascuno |
| `alignment_abc.csv` | §9.1 | A falsi allarmi, B allineamento delle sagome, C legame |
| `alignment_shift.csv` | §9.3 | D riferimento spostato di 0/2/4/8 px |
| `alignment_training.csv` | §9.4 | E disallineamento in training contro test |
| `appearance_test.csv`, `appearance_training.csv` | §9.5 | F differenza di colore test/riferimento dentro l'oggetto |
| `missed_defects.csv` | §9.6 | A' difetti sotto la mediana delle `good` |
| `appearance_perturbed.csv` | §9.6 | G variazione di aspetto aggiunta al riferimento |
| `ablation_local_aug.csv` | §10.1 | ablation `localaug` (testa riallenata) |
| `localaug_checks.csv`, `localaug_perturbed.csv` | §10.2 | A, A', F2 e G sulla testa `localaug` |
| `appearance_parts.csv`, `appearance_parts_link.csv` | §11.1 | H parti della differenza (morbida/fine, spigoli, punti luminosi) e legame col punteggio |
| `cat_pose_check.csv` | §11.3 | prima parte del controllo visivo delle pose su Cat (20 immagini) |
| `cat_pose_check_all.csv` | §11.3 | controllo completo (36 immagini `good`, #28 dubbia) |
| `image_score_topk.csv` | §11.4 | image AUROC con score massimo e media dei top-100 pixel |

Nelle analisi (§9–§11) l'immagine di test è il render Blender di MAD-Sim, il riferimento il render dello splat.
