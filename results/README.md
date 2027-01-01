# results/
Solo metriche (CSV/JSON), formato in docs/DATA_CONTRACT.md §4. Niente immagini né modelli.

## Da quali run vengono i numeri di P1

| File | Run sul Drive |
|---|---|
| `p1_reproduction.csv` | run ufficiali `a1_*` (Tab. 1 riproduzione e Tab. 2) |
| `p1/ablation.csv`, `pose_steps` | `k25_s0`, `k100_s0`, `default_s0`, `k300_s0`: stessi splat e stesse pose coarse degli `a1_*` |
| `p1/ablation.csv`, `gs_iters` | `iters3k_s0`, `iters7k_s0`, `iters15k_s0`, `default_s0`; per `02Unicorn` un training a parte, `splats/b3_02unicorn_30k_s0` e `runs/b3unicorn*_s0`, perché dell'originale c'è solo il 30k |
| `p1/ablation.csv`, `views` | `views42_s0` (subset `MAD-Sim_Subsets/0.2_0`), `views105_s0` (`0.5_0`), `default_s0` per 210: per 42 e 105 splat nuovi (`splats/views*_s0`, 30k iterazioni, seed 0) e pose coarse ricalcolate con LoFTR sulle sole viste del subset; notebook `04_ablation_b4`, 20–21 dic 2026 |

Le righe di default dell'ablation possono quindi differire un poco dalla riproduzione (16Cat 82,3 contro 81,0).

## Estensioni (`ext/`)

| File | Da dove viene |
|---|---|
| `ext/dinov2_{main,runs,perturb}*.csv` | B5, `extensions/dinov2/`: mappe di DINOv2 calcolate dai `refs/` delle run `a1_*` (main), delle run di B3/B4 (runs) e di `default_s0` con errori controllati (perturb); EfficientNet dalle mappe salvate dalle stesse run; notebook `05_dinov2_b5`, 21 dic 2026 |
| `ext/dinov2_head*.csv` | B6, `extensions/dinov2/head.py`: teste della Parte 3 su DINOv2 ViT-S/14 (addestrate in B6) e su EfficientNet-B4 (quelle di D3), entrambe sui dataset `synth_*_v3` (seed 0), valutate sul test reale con i `refs/` delle run `a1_*`; `perturb` sui refs di `default_s0`; notebook `06_dinov2_b6`, 31 dic 2026 – 1 gen 2027 |
