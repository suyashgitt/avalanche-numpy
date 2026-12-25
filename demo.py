"""Replay a shared graph, inspect predictions and verify both saved checkpoints."""

from train import Model, dataset
from avalanche import Tensor, SelfAttention
import numpy as np

labels = [
    "T-shirt",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Boot",
]


def replay(name):
    _, _, x, y = dataset(name)
    m = Model(name)
    m.load(name + ".npz")
    pred = m.predict(x)
    cm = np.bincount(10 * y.astype(int) + pred, minlength=100).reshape(10, 10)
    np.testing.assert_array_equal(
        cm, np.loadtxt(name + "_confusion.csv", delimiter=",")
    )
    print(name, f"{np.trace(cm)}/{cm.sum()} correct")
    classes = labels if name == "fashion" else list("0123456789")
    np.fill_diagonal(cm, 0)
    a, b = np.unravel_index(cm.argmax(), cm.shape)
    print("Most frequent error:", classes[a], "as", classes[b], cm[a, b], "times")
    sample = np.where((y == a) & (pred == b))[0][0]
    print("Example test index", sample)
    for row in x[sample]:
        print("".join(" .:-=+*#%@"[int(v) * 9 // 255] * 2 for v in row))
    p = m(x[[sample]]).softmax().data[0]
    for j in p.argsort()[::-1][:3]:
        print(classes[j], f"{p[j]:.1%}")


if __name__ == "__main__":
    x = Tensor(3.0, True)
    a = x * x
    z = a + a * x
    z.backward()
    print("x = 3, a = x*x, z = a + a*x", "z =", z.data, "dz/dx =", x.grad)
    np.random.seed(42)
    tokens = Tensor(np.random.randn(2, 6, 8).astype("f"), True)
    out = SelfAttention(8)(tokens)
    out.mean().backward()
    print(
        "Attention output and input gradient shapes", out.data.shape, tokens.grad.shape
    )
    for name in ["mnist", "fashion"]:
        replay(name)
