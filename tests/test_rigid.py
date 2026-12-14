"""CPU checks that do not require external checkpoints or simulators."""

import unittest

import torch

from rigid.alignment import Alignment, teacher_maps, transport
from rigid.train import EMA, lr_factor


class TestRigid(unittest.TestCase):
    def test_attention_blocks(self):
        # One special token and four patches per view.
        raw = torch.arange(100, dtype=torch.float).reshape(1, 10, 10)
        maps = list(teacher_maps(raw, 1, 4))
        self.assertEqual(len(maps), 3)
        for actual, (i, j) in zip(maps, [(1, 6), (1, 1), (6, 6)]):
            expected = raw[:, i : i + 4, j : j + 4]
            torch.testing.assert_close(
                actual, expected / expected.sum(-1, keepdim=True)
            )

    def test_transport_uses_2d_coordinates(self):
        rows = torch.eye(4)[None]

        # On a 2x2 grid the horizontal and vertical neighbors are equidistant.
        def distance(i):
            return transport(rows[:, :1], rows[:, i : i + 1])

        torch.testing.assert_close(distance(1), distance(2))
        self.assertLess(distance(0), distance(1))
        self.assertLess(distance(1), distance(3))

    def test_gradients(self):
        torch.manual_seed(1)
        module = Alignment(16, 4)
        tokens = torch.randn(2, 8, 16, requires_grad=True)
        teacher = torch.rand(2, 20, 20, requires_grad=True)
        loss = module(tokens, teacher, 1)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNone(teacher.grad)
        for p in [tokens, module.q_proj.fc1.weight, module.k_proj.fc1.weight]:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_schedule_and_ema(self):
        self.assertEqual(
            [lr_factor(s) for s in (0, 500, 1000, 19999, 20000)], [0, 0.5, 1, 1, 0.1]
        )
        weight = torch.tensor([1.0])
        ema = EMA([weight])
        weight.fill_(2)
        ema.update()
        torch.testing.assert_close(ema.shadow[0], torch.tensor([1.001]))


if __name__ == "__main__":
    unittest.main()
