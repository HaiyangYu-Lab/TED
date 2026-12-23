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

## Follow-up: reference selection and size

A new fixed-partition evaluation used eight benign and eight positive models per
condition with disjoint reference candidates, 128 calibration rows and 128 paired
queries. Compare matched BadNets probes and nested sets of 256 versus 512 correctly
classified reference images. Positive-model mean input AUROC:

| Condition | Stored / 256 references | Matched / 256 references | Matched / 512 references |
|---|---:|---:|---:|
| BadNets | .4973 | .7421 | .7758 |
| BPP | .6855 | .6855 | .7002 |
| SIG | .9177 | .9177 | .9654 |

For SIG, TPR increased from .6143 to .7656 and FPR from .0459 to .0684. The
ranking score was fixed. On the previously seen SIG models, the mean input AUROC
was .5223 with shuffled references, .8091 with first-correct references, and
.8326 with first-correct references excluding all calibration and query IDs.
This exploratory comparison supports sensitivity to reference composition even
without overlap. The original CLI keeps its fixed 256-reference protocol; the
512-reference comparison used a separate private harness and disjoint partitions.
Do not choose references using test scores. No new generalized detection claim
is made; performance varies by checkpoint, and model-specific BadNets probes
require known training metadata.
