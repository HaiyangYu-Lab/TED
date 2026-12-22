# CIFAR-10 paired input evaluation

Use the layout in README.md and trusted assets for each condition:

```bash
for a in badnet bpp sig; do
  python -m ted --data data --poison "assets/$a.pt" --benign assets/clean \
    --backdoored "assets/$a" --ids 50 51 52 53 54 55 56 57 --seed 42 --output "results/$a.json"
done
```

Each condition uses eight positive checkpoints and the same eight controls.
For each model, fit on 256 correctly classified clean examples, calibrate on
128 separate clean inputs (nominal 5% FPR), and evaluate 128 held-out pairs.
Input metrics average over positive checkpoints. Model AUROC ranks all 16 by
mean distance gap. Chance AUROC is 0.5. No model cutoff was selected.

This CPU evaluation uses one seed and a small sample. Preprocessing differences
and weak trigger response can affect the results. Exact numerical replication
requires the private checkpoints and paired inputs.

| Condition | Input AUROC | TPR | FPR | F1 | Target response | Model AUROC |
|---|---:|---:|---:|---:|---:|---:|
| BadNets | .5011 | .0723 | .0762 | .1243 | .0283 | .3750 |
| BPP | .6454 | .2451 | .0654 | .3651 | .5215 | .9844 |
| SIG | .5223 | .0918 | .0566 | .1220 | .8750 | .2188 |

Target response measures the fraction of triggered inputs classified as
zero. BadNets had little target response, close to the controls (.0166).
BPP showed the clearest separation even with four unchanged pairs retained.
SIG was inconsistent: three of eight positive checkpoints had input AUROC
below .14 despite classifying all triggered examples as zero. Seven of eight
controls had positive SIG distance gaps. The fixed model score failed here.

Earlier GBD runs averaged .4968, .6417 and .9554 input AUROC respectively
on ten positive checkpoints per condition with 256 inputs per group. The
SIG result did not carry over. Different checkpoints, reference selection
and paired sampling prevent attribution to any one factor. Calibration
affects the flagging metrics but cannot explain the AUROC difference.
