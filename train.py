import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import gzip, time, argparse, urllib.request, hashlib
from pathlib import Path
import numpy as np
from avalanche import Tensor, Linear, Conv2D, MaxPool2D, ReLU, Adam, cross_entropy


def fetch(name, checksum):
    path = Path("data") / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        root = (
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
            if name == "mnist.npz"
            else "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
        )
        urllib.request.urlretrieve(root + name, path)
    if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Damaged dataset: remove {path} and retry")
    return path


def dataset(name):
    if name == "mnist":
        with np.load(fetch("mnist.npz", "8a61469f7ea1b51cbae51d4f78837e45")) as f:
            return tuple(f[k] for k in ["x_train", "y_train", "x_test", "y_test"])
    hashes = iter(
        [
            "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
            "25c81989df183df01b3e8a0aad5dffbe",
            "bef4ecab320f06d8554ea6380940ec79",
            "bb300cfdad3c16e7a12a480ee83cd310",
        ]
    )
    arrays = []
    for split in ["train", "t10k"]:
        for kind, offset in [("images-idx3", 16), ("labels-idx1", 8)]:
            with gzip.open(fetch(f"{split}-{kind}-ubyte.gz", next(hashes))) as f:
                a = np.frombuffer(f.read(), np.uint8, offset=offset)
                arrays.append(a.reshape(-1, 28, 28) if offset == 16 else a)
    return arrays


class Model:
    def __init__(self, name):
        self.conv = Conv2D(1, 12) if name == "fashion" else None
        self.hidden = Linear(
            13 * 13 * 12 if self.conv else 784, 128 if self.conv else 256
        )
        self.head = Linear(self.hidden.b.data.size, 10)
        self.params = [
            p for l in (self.conv, self.hidden, self.head) if l for p in l.parameters()
        ]

    def __call__(self, images, training=False):
        x = Tensor((images.astype("f")[..., None] / 255 - 0.3) * 3)
        if self.conv:
            x = ReLU()(MaxPool2D()(self.conv(x)))
        x = self.hidden(x.reshape(len(images), -1)).relu()
        if training:
            x = x * ((np.random.rand(*x.data.shape) > 0.25).astype("f") / 0.75)
        return self.head(x)

    def load(self, path):
        with np.load(path) as f:
            for i, p in enumerate(self.params):
                p.data[:] = f[f"arr_{i}"]

    def predict(self, x):
        return np.concatenate(
            [self(b).data.argmax(1) for b in np.array_split(x, max(1, len(x) // 128))]
        )


def run(name, epochs, out):
    np.random.seed(42)
    x, y, xt, yt = dataset(name)
    model = Model(name)
    opt = Adam(model.params)
    out.mkdir(exist_ok=True, parents=True)
    best = -1
    path = out / (name + ".npz")
    with (out / (name + ".csv")).open("w") as log:
        print("epoch,train_loss,train_accuracy,val_accuracy,seconds,lr", file=log)
        for ep in range(1, epochs + 1):
            start = time.perf_counter()
            opt.lr = 0.001 if ep <= 6 else (0.00035 if ep <= 10 else 0.00012)
            total = hits = 0
            order = np.random.permutation(55000)
            for i in range(0, len(order), 128):
                ids = order[i : i + 128]
                opt.zero_grad()
                logits = model(x[ids], True)
                loss = cross_entropy(logits, y[ids])
                loss.backward()
                opt.step()
                total += float(loss.data) * len(ids)
                hits += (logits.data.argmax(1) == y[ids]).sum()
                del logits, loss
            acc = (model.predict(x[55000:]) == y[55000:]).mean()
            row = f"{ep},{total/55000:.6f},{hits/55000:.6f},{acc:.6f},{time.perf_counter()-start:.3f},{opt.lr}"
            print(row, flush=True)
            print(row, file=log, flush=True)
            if acc > best:
                best = acc
                np.savez(path, *[p.data for p in model.params])
    model.load(path)
    pred = model.predict(xt)
    np.savetxt(
        out / (name + "_confusion.csv"),
        np.bincount(10 * yt.astype(int) + pred, minlength=100).reshape(10, 10),
        delimiter=",",
        fmt="%d",
    )
    print("Test accuracy", np.mean(yt == pred))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["fashion", "mnist"])
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run(args.name, args.epochs, args.out)
