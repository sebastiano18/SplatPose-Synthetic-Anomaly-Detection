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
`common/` and `docs/DATA_CONTRACT.md`. The horizontal camera FOV is read from
`camera_angle_x` in the same training transform file; `--fov` can override it
in radians.

### Unicorn v2 for Missing

To regenerate Unicorn after reviewing `synth_unicorn_v1`, use a fresh dataset
name and the command below:

```powershell
python -m editing.generate_dataset --run default_s0 --classes 02Unicorn --dataset synth_unicorn_v2 --edits 52 --views 24 --seed 0 --missing-fraction 0.05 --jitter-rotation-deg 0.5 --jitter-translation-fraction 0.005
```

Missing now removes a contiguous local group of 5% of the splats,
large enough to expose the background as a surface gap. Set `--missing-count`
to use an explicit number for a particular splat. Stains and Burrs retain their
previous default sizes and edit parameters. Pose jitter applies to
`ref_jitter.png`; the clean reference and edited image remain rendered at the
sampled pose. The selected jitter settings are saved in dataset metadata.

Each edit gets an independent seed; the 80/20 split is assigned by edit ID.
`edit.json` records selected Gaussian indices and original/replacement values.
For `Missing`, the mask pass uses a clean model so deleted opacity does not
erase the target. Burrs clone only source splats whose activated opacity is
greater than 0.5, retain each source opacity, and offset copies along estimated
local PCA normals. The normal sign is oriented away from the point-cloud center,
which is a useful approximation for object-like splats but can be ambiguous on
concave or disconnected geometry.

Optional P3 variants can be generated with `--variants`:

```powershell
python -m editing.generate_dataset --run default_s0 --classes 02Unicorn 03Mallard 07Owl 16Cat --variants all by-type leave-one-type-out --edits 12 --views 24
```

### Q3: training-set size curve

Q3 uses 100, 300, 1000, and 3000 **training views per object**. Generate one
base dataset containing all three defect types, then have the detector create
deterministic, nested subsets from training edit IDs. Keep all views from an
edit in the same subset because the 24 views of one edit are correlated. Include
both normal (`label=0`) and defective (`label=1`) examples, and balance edit IDs
across defect types as closely as possible.

For 24 views per edit, 52 edits per defect type produce 156 edit groups and
3744 views total. The generator assigns about 20% of edit groups to validation;
with seed 0, the remaining 125 training edits provide exactly 3000 training
views. Smaller nested subsets can use approximately 4, 13, and 42 training
edits (96, 312, and 1008 views); report the actual view counts. Example for one
class:

```powershell
python -m editing.generate_dataset --run default_s0 --classes 02Unicorn --dataset synth_q3_v1 --edits 52 --views 24 --seed 0 --variants all
```

The separate `sizes` variant has different semantics: it generates datasets
with 100, 300, 1000, and 3000 **edits per defect type**. With 24 views per edit,
the largest dataset contains 216,000 views across all three defect types. That
large rendering curve is not needed when Q3 is defined in training views.

Use unique dataset names when changing generator configuration. Isolated-type
datasets are named `<dataset>_<type>` and leave-one-type-out datasets
`<dataset>_without_<held-out-type>`; these variants are optional when the
detector can filter the combined dataset while retaining normal examples.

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

