# editing/ — owner: C (Parte 2)

This package edits trained degree-0 Gaussian splats and writes the P2 synthetic
dataset under `$SPLATPOSE_ROOT/synthetic/`. It does not store generated images,
splats, or checkpoints in this repository.

## Generate a dataset

Use the project environment with a compiled CUDA `diff-gaussian-rasterization`
extension and set `SPLATPOSE_ROOT` to the shared Drive root. For example:

```powershell
$env:SPLATPOSE_ROOT = "/content/drive/MyDrive/SplatPose_shared"
python -m editing.generate_dataset --run default_s0 --classes 02Unicorn --dataset synth_v1 --edits 12 --views 24 --seed 0
```

The named splat must exist at
`$SPLATPOSE_ROOT/splats/<run>/<class>/point_cloud/iteration_<N>/point_cloud.ply`.
Views are sampled from training camera poses with `generate_samples` from
`prepare_lego_ad.py`, using the train-only
`$SPLATPOSE_ROOT/data/MAD-Sim_3dgs/<class>/transforms_train.json` by default.
Alternatively pass `--train-transforms path/to/transforms_train.json` or a
training-only c2w Blender pose array with `--poses poses.npy` (shape `(N,4,4)`).
The generator never reads test poses or MAD test images. Render size,
background, output paths, soft masks, metadata and visibility labels follow
`common/` and `docs/DATA_CONTRACT.md`.

Each edit gets an independent seed; the 80/20 split is assigned by edit ID.
`edit.json` records selected Gaussian indices and original/replacement values.
For `Missing`, the mask pass uses a clean model so deleted opacity does not
erase the target. Burrs duplicate nearby surface splats, offset along estimated
local PCA normals. The normal sign is oriented away from the point-cloud center,
which is a useful approximation for object-like splats but can be ambiguous on
concave or disconnected geometry.

Optional P3 variants can be generated with `--variants`:

```powershell
python -m editing.generate_dataset --run default_s0 --classes 02Unicorn 03Mallard 07Owl 16Cat --variants all by-type leave-one-type-out --edits 12 --views 24
```

For the full size curve (100, 300, 1000, and 3000 edits per defect type), add
`sizes`. This is a large GPU rendering job; run a class at a time and use unique
dataset names/versions when changing generator configuration. Isolated-type
datasets are named `<dataset>_<type>` and leave-one-type-out datasets
`<dataset>_without_<held-out-type>`.

## Qualitative gallery

After generation, build an HTML gallery from the first view of each edit:

```powershell
python -m editing.build_gallery --dataset synth_v1 --classes 02Unicorn 03Mallard 07Owl 16Cat
```

This writes `gallery.html` beside each class index on the shared Drive. Compare
the edit, same-pose clean reference, jittered reference and soft mask. Stains
are localized color changes, Missing removes surface coverage, and Burrs raise
copied splats. The renders show whether a defect is visible and localized;
they do not guarantee photo-realistic shading or the material cues found in
real MAD defects. Very small defects and edits on the far side of the object
often produce negative (`good`) views, as specified by the 10-pixel threshold.

The actual Gaussian rasterizer in this branch is CUDA-only. The scripts report
a direct error if CUDA, a compiled rasterizer, the requested PLY, or `SPLATPOSE_ROOT`
is unavailable.
