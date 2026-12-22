TED usage
=========

From the repository root with the files described in README.md::

   python -m ted --data data --poison assets/test.pt --benign assets/clean --backdoored assets/positive --ids 50 51 --output results/example.json

The default device is CPU. ``--device cuda`` runs classifier inference on a
GPU; ranks and PCA stay on CPU. The output path must be new. Keep reports
private: they include file fingerprints, sampled indices and score vectors.

Shuffle test indices with seed 42. For each checkpoint take the first 256
correct predictions among the first 512 rows as references. Fewer than 256
stops evaluation. Use the next 128 clean rows to calibrate. From remaining
non-target rows take 128 paired clean and triggered examples.

Flatten the first eight convolution outputs. At each layer sort references
by Euclidean distance. Record the zero-based rank of the first matching
predicted class. Self cannot match but retains its position. A missing match
gets rank 256. Standardize on reference ranks and fit full-SVD PCA retaining
95 percent variance. Score by distance to the projected reference mean.
Flag scores above the clean calibration 95th percentile. Reports list
calibration, clean and triggered scores in that order. The secondary model
score is triggered minus clean mean distance; higher suggests a backdoor.
