import unittest
import numpy as np
from avalanche import Tensor, Conv2D, Adam, SGD, MaxPool2D, cross_entropy, SelfAttention


class Engine(unittest.TestCase):
    def setUp(self):
        np.random.seed(3)

    def test_branch(self):
        x = Tensor(3.0, True)
        a = x * x
        z = a + a * x
        z.backward()
        self.assertEqual(x.grad, 33)
        z.backward()
        self.assertEqual(x.grad, 66)

    def test_broadcast(self):
        x = Tensor(np.ones((2, 1, 4)), True)
        b = Tensor(np.arange(3.0).reshape(3, 1), True)
        (x * b + b).sum().backward()
        np.testing.assert_array_equal(b.grad, np.full((3, 1), 16.0))
        np.testing.assert_array_equal(x.grad, np.full((2, 1, 4), 3.0))

    def test_conv_overlap(self):
        x = Tensor(np.ones((1, 3, 3, 1)), True)
        c = Conv2D(1, 1, 2)
        c.w.data.fill(1)
        c(x).sum().backward()
        np.testing.assert_array_equal(
            x.grad.squeeze(), [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
        )

    def test_pool_tie(self):
        x = Tensor(np.ones((1, 3, 3, 1)), True)
        MaxPool2D()(x).sum().backward()
        np.testing.assert_array_equal(
            x.grad.squeeze(), [[1, 0, 0], [0, 0, 0], [0, 0, 0]]
        )

    def test_extreme_logits(self):
        z = Tensor([[10000.0, -10000.0]], True)
        l = cross_entropy(z, [1])
        l.backward()
        self.assertEqual(l.data, 20000)
        np.testing.assert_array_equal(z.grad, [[1, -1]])

    def test_optimizers(self):
        for cls in [SGD, Adam]:
            p = Tensor(2.0, True)
            o = cls([p], 0.1)
            for _ in range(10):
                o.zero_grad()
                (p * p).backward()
                o.step()
            self.assertLess(abs(p.data), 1.1)

    def test_attention_finite_difference(self):
        x = Tensor(np.random.randn(2, 4, 3), True)
        layer = SelfAttention(3)
        weights = np.random.randn(2, 4, 3)

        def objective():
            return (layer(x) * weights).sum()

        objective().backward()
        for idx in np.ndindex(x.data.shape):
            start = x.data[idx]
            x.data[idx] = start + 1e-5
            hi = objective().data
            x.data[idx] = start - 1e-5
            lo = objective().data
            x.data[idx] = start
            self.assertAlmostEqual(x.grad[idx], (hi - lo) / 2e-5, places=6)

    def test_nonscalar(self):
        with self.assertRaises(ValueError):
            Tensor([1.0, 2.0], True).backward()
