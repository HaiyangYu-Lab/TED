# TED: Topological Evolution Dynamics

Evaluate input-level backdoor detection on CIFAR-10 ResNet-18 models.
This adaptation fits a distance-based PCA detector to activation ranks for
each classifier. A secondary score ranks checkpoints using known trigger pairs.

## Installation and example

Use a fresh Python 3.11 conda environment on Linux. Poetry uses the active
environment. From the repository root:

```bash
conda create -n ted python=3.11 -y
conda activate ted
python -m pip install -r requirements.list.txt
# Alternative: poetry install --no-root
python -m ted --help
python -m unittest discover -s tests
python -m sphinx -W -b html docs docs/_build
python -m ted --data data --poison assets/test.pt --benign assets/clean \
  --backdoored assets/positive --ids 50 51 --seed 42 --output results/run.json
```

Place extracted CIFAR-10 Python batches in `data/cifar-10-batches-py/`.
Supply `50.pth` and `51.pth` in both model folders for this example. Use
raw `torchvision.models.resnet18(num_classes=10)` state dictionaries with
the default stem. Only load trusted files. Supply `assets/test.pt` as a
`torch.save` list of 10,000 `(triggered_image, 0, 1, original_label)` rows
in CIFAR-10 test order (target zero, poison indicator one). Images are
model-ready float32 tensors of shape 3×32×32. Clean RGB inputs in [0,1]
use means (0.4914, 0.4822, 0.4465) and standard deviations (0.2023, 0.1994,
0.2010). Triggered inputs are used as supplied. Verify scales and pairing.
See [results](RESULTS.md) and `docs/index.rst` for the evaluation rules.

## Attribution

Mo et al., [Robust Backdoor Detection for Deep Learning via Topological
Evolution Dynamics](https://arxiv.org/abs/2312.02673). See the
[authors' repository](https://github.com/tedbackdoordefense/ted) and
[upstream MIT notice](UPSTREAM-LICENSE.txt). This implementation follows
the GBD distance-PCA adaptation with separate clean calibration and paired
evaluation. It does not reproduce the original attack training or notebook.
