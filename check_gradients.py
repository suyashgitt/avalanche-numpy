"""Run identical frozen checkpoints through two gradient computations. No torch training."""

from train import Model, dataset
from avalanche import Tensor, SelfAttention, MaxPool2D, cross_entropy
import torch
import torch.nn.functional as F
import numpy as np
import time

torch.set_num_threads(1)


def ref(x):
    return torch.tensor(x, requires_grad=True)


def check(a, b):
    g = b.grad.numpy()
    np.testing.assert_allclose(a.grad, g, atol=2e-5, rtol=1e-4)
    return np.max(np.abs(a.grad - g))


def extra():
    np.random.seed(51)
    m = SelfAttention(8)
    x = Tensor(np.random.randn(3, 6, 8).astype("f"), True)
    r = ref(x.data)
    ps = [ref(p.data) for p in m.parameters()]
    q, k, v = [r @ w + b for w, b in zip(ps[::2], ps[1::2])]
    target = ((q @ k.transpose(-1, -2)) * 8**-0.5).softmax(-1) @ v
    target.mean().backward()
    m(x).mean().backward()
    print(
        "Attention max error",
        max(check(a, b) for a, b in zip([x] + m.parameters(), [r] + ps)),
    )
    x = Tensor(np.ones((2, 5, 5, 3), "f"), True)
    r = ref(x.data)
    MaxPool2D()(x).sum().backward()
    F.max_pool2d(r.permute(0, 3, 1, 2), 2).sum().backward()
    print("Pool tie max error", check(x, r))


def audit(name):
    _, _, images, y = dataset(name)
    model = Model(name)
    model.load(name + ".npz")
    params = [ref(p.data) for p in model.params]

    def numpy_pass():
        for p in model.params:
            p.grad = None
        out = model(images[i : i + 100])
        loss = cross_entropy(out, y[i : i + 100])
        loss.backward()
        return out.data

    def torch_pass():
        for p in params:
            p.grad = None
        x = (torch.from_numpy(images[i : i + 100].copy()).float() / 255 - 0.3) * 3
        if model.conv:
            w, b = params[:2]
            x = F.conv2d(x[:, None], w.reshape(3, 3, 1, 12).permute(3, 2, 0, 1), b)
            x = F.max_pool2d(x, 2).relu().permute(0, 2, 3, 1)
        w, b, v, c = params[-4:]
        out = (x.reshape(len(x), -1) @ w + b).relu() @ v + c
        F.cross_entropy(out, torch.tensor(y[i : i + 100], dtype=torch.long)).backward()
        return out.detach().numpy()

    i = 0
    for _ in range(5):
        numpy_pass()
        torch_pass()
    times = [[], []]
    hits = [0, 0]
    error = 0
    diff = 0
    for i in range(0, len(y), 100):
        outputs = [None, None]
        for j in ([0, 1] if i % 200 == 0 else [1, 0]):
            start = time.perf_counter()
            outputs[j] = (numpy_pass, torch_pass)[j]()
            times[j].append(1000 * (time.perf_counter() - start))
            hits[j] += int((outputs[j].argmax(1) == y[i : i + 100]).sum())
        diff += int((outputs[0].argmax(1) != outputs[1].argmax(1)).sum())
        error = max(error, max(check(a, b) for a, b in zip(model.params, params)))
    print(
        name,
        hits,
        "prediction disagreements",
        diff,
        "max abs grad error",
        error,
        "median ms",
        np.median(times, axis=1),
    )


if __name__ == "__main__":
    print("NumPy", np.__version__, "Torch", torch.__version__)
    extra()
    for name in ("mnist", "fashion"):
        audit(name)
