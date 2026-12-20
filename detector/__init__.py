"""Part 3: a light head on a frozen backbone, trained on synthetic defects only.

- ``detector.model``        frozen backbone + single-stream / two-stream head
- ``detector.data``         synthetic dataset (contract §6), 2D placeholder defects, MAD test set
- ``detector.placeholder``  CutPaste/DRAEM-style 2D defects on the training images (task D1)
- ``detector.train``        training with model selection on the synthetic validation split only
- ``detector.infer``        anomaly maps on the real MAD-Sim test set + evaluation (contract §5, §7)
- ``detector.experiments``  Table 2 and the four questions of Part 3
- ``detector.report``       tables and figures from the saved results
"""
