import unittest

import numpy as np
import torch
from ted import distances, parse, rank


class TestTED(unittest.TestCase):
    def test_self_exclusion_and_missing_label(self):
        x = torch.tensor([[0.],[1.],[3.],[.2],[1.9]])
        pred = torch.tensor([0,1,0,0,2])
        self.assertEqual(rank(x,pred,torch.arange(3)).tolist(),[2,3,2,0,3])

    def test_query_independence(self):
        ref = np.random.default_rng(42).normal(size=(32,8))
        q = np.stack([ref.mean(0),ref[0],ref[0]*100])
        scores = distances(ref,q)
        np.testing.assert_allclose(scores[:2],distances(ref,q[:2]),atol=1e-10)
        self.assertGreater(scores[2],scores[1])

    def test_config(self):
        args = parse('--data d --poison p --benign b --backdoored a --output o.json --ids 1 2'.split())
        self.assertEqual(args.ids,[1,2])
