"""Avalanche. Reverse-mode differentiation over NumPy arrays."""

import numpy as np


def reduce_to(g, shape):
    while g.ndim > len(shape):
        g = g.sum(0)
    for i, d in enumerate(shape):
        if d == 1 and g.shape[i] != 1:
            g = g.sum(i, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, requires_grad=False, edges=()):
        self.data = np.asarray(data)
        self.edges = [(x, f) for x, f in edges if x.requires_grad]
        self.requires_grad = requires_grad or bool(self.edges)
        self.grad = None

    def backward(self, grad=None):
        if grad is None and self.data.size != 1:
            raise ValueError("Supply an upstream gradient")
        order = []
        seen = set()

        def visit(t):
            if t in seen:
                return
            seen.add(t)
            for p, _ in t.edges:
                visit(p)
            order.append(t)

        visit(self)
        # Local derivatives are fresh for each traversal. Leaves accumulate.
        pending = {self: np.ones_like(self.data) if grad is None else np.asarray(grad)}
        if pending[self].shape != self.data.shape:
            raise ValueError("Gradient shape mismatch")
        for t in reversed(order):
            g = pending.pop(t)
            if not t.edges:
                t.grad = g.copy() if t.grad is None else t.grad + g
            else:
                t.grad = g
            for p, vjp in t.edges:
                part = reduce_to(vjp(g), p.data.shape)
                pending[p] = pending[p] + part if p in pending else part

    def __add__(self, b):
        b = wrap(b)
        return Tensor(self.data + b.data, edges=[(self, lambda g: g), (b, lambda g: g)])

    __radd__ = __add__

    def __mul__(self, b):
        b = wrap(b)
        return Tensor(
            self.data * b.data,
            edges=[(self, lambda g: g * b.data), (b, lambda g: g * self.data)],
        )

    __rmul__ = __mul__

    def __neg__(self):
        return self * (-1)

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return b + (-self)

    def __matmul__(self, b):
        b = wrap(b)
        if min(self.data.ndim, b.data.ndim) < 2:
            raise ValueError("Expected matrices or batches of matrices")
        return Tensor(
            self.data @ b.data,
            edges=[
                (self, lambda g: g @ b.data.swapaxes(-1, -2)),
                (b, lambda g: self.data.swapaxes(-1, -2) @ g),
            ],
        )

    def transpose(self, *axes):
        return Tensor(
            self.data.transpose(axes),
            edges=[(self, lambda g: g.transpose(np.argsort(axes)))],
        )

    def reshape(self, *shape):
        return Tensor(
            self.data.reshape(shape),
            edges=[(self, lambda g: g.reshape(self.data.shape))],
        )

    def sum(self):
        return Tensor(
            self.data.sum(),
            edges=[(self, lambda g: np.broadcast_to(g, self.data.shape))],
        )

    def mean(self):
        return self.sum() * (1 / self.data.size)

    def relu(self):
        return Tensor(
            np.maximum(self.data, 0), edges=[(self, lambda g: g * (self.data > 0))]
        )

    def softmax(self):
        e = np.exp(self.data - self.data.max(-1, keepdims=True))
        p = e / e.sum(-1, keepdims=True)
        return Tensor(
            p, edges=[(self, lambda g: p * (g - (p * g).sum(-1, keepdims=True)))]
        )


def wrap(x):
    return x if isinstance(x, Tensor) else Tensor(x)


def cross_entropy(x, y):
    z = x.data - x.data.max(1, keepdims=True)
    idx = np.arange(len(z)), np.asarray(y)
    e = np.exp(z)
    s = e.sum(1)
    loss = (np.log(s) - z[idx]).mean()
    dx = e / s[:, None]
    dx[idx] -= 1
    return Tensor(loss, edges=[(x, lambda g: dx * (g / len(z)))])


class Layer:
    def parameters(self):
        return []


class Linear(Layer):
    def __init__(self, n, m):
        self.w = Tensor((np.random.randn(n, m) * np.sqrt(2 / n)).astype("f"), True)
        self.b = Tensor(np.zeros(m, "f"), True)

    def parameters(self):
        return [self.w, self.b]

    def __call__(self, x):
        return x @ self.w + self.b


class ReLU(Layer):
    def __call__(self, x):
        return x.relu()


class Conv2D(Linear):
    """Valid stride-one NHWC convolution. Each row holds one patch."""

    def __init__(self, cin, cout, k=3):
        super().__init__(k * k * cin, cout)
        self.k = k

    def __call__(self, x):
        n, h, w, c = x.data.shape
        k = self.k
        a, b = h - k + 1, w - k + 1
        patches = np.lib.stride_tricks.sliding_window_view(x.data, (k, k), axis=(1, 2))
        cols = patches.transpose(0, 1, 2, 4, 5, 3).reshape(n * a * b, -1)

        def fold(g):
            out = np.zeros_like(x.data)
            blocks = g.reshape(n, a, b, k, k, c)
            for i in range(k):
                for j in range(k):
                    out[:, i : i + a, j : j + b] += blocks[:, :, :, i, j]
            return out

        return super().__call__(Tensor(cols, edges=[(x, fold)])).reshape(n, a, b, -1)


class MaxPool2D(Layer):
    """Non-overlapping 2x2 windows, first maximum wins ties."""

    def __call__(self, x):
        u = x.data
        h, w = u.shape[1] // 2 * 2, u.shape[2] // 2 * 2
        a, b, c, d = [u[:, i:h:2, j:w:2] for i in range(2) for j in range(2)]
        top = np.maximum(a, b)
        bottom = np.maximum(c, d)

        def route(g):
            out = np.zeros_like(u)
            t = g * (top >= bottom)
            s = g * (top < bottom)
            for (i, j), v in zip(
                [(0, 0), (0, 1), (1, 0), (1, 1)],
                (t * (a >= b), t * (a < b), s * (c >= d), s * (c < d)),
            ):
                out[:, i:h:2, j:w:2] = v
            return out

        return Tensor(np.maximum(top, bottom), edges=[(x, route)])


class SGD:
    def __init__(self, params, lr=0.01):
        self.params = list(params)
        self.lr = lr

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data -= self.lr * p.grad


class Adam(SGD):
    def __init__(self, params, lr=0.001):
        super().__init__(params, lr)
        self.state = {}

    def step(self):
        for p in self.params:
            if p.grad is None:
                continue
            if p not in self.state:
                self.state[p] = (0, np.zeros_like(p.data), np.zeros_like(p.data))
            t, m, v = self.state[p]
            t += 1
            m *= 0.9
            m += 0.1 * p.grad
            v *= 0.999
            v += 0.001 * p.grad**2
            p.data -= self.lr / (1 - 0.9**t) * m / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
            self.state[p] = t, m, v


class SelfAttention(Layer):
    """Single head, bidirectional. Input shape (batch, tokens, width)."""

    def __init__(self, width):
        self.projections = [Linear(width, width) for _ in range(3)]
        self.scale = width**-0.5

    def parameters(self):
        return [p for proj in self.projections for p in proj.parameters()]

    def __call__(self, x):
        q, k, v = [proj(x) for proj in self.projections]
        scores = (q @ k.transpose(0, 2, 1)) * self.scale
        return scores.softmax() @ v
