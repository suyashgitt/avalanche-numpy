# Avalanche · What happens inside loss.backward()?

A small reverse-mode differentiation engine and two image classifiers built with NumPy. Start with [the five-minute narrated demo](Avalanche.mp4), read the [experiment report](Report.md), or draw a digit locally.

| Official test split | Model | Target | Correct / 10,000 | Accuracy |
|---|---|---:|---:|---:|
| MNIST | MLP | 97% | 9,822 | **98.22%** |
| Fashion-MNIST | CNN | 90% | 9,138 | **91.38%** |

![Loss, training accuracy and validation accuracy over 14 epochs](curves.png)

## Try it in two minutes

From the extracted project directory with Python 3.10 or newer, run

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python playground.py
```

Open [the local digit lab](http://127.0.0.1:8765). Draw a large digit with a little space around it. Lift the pointer to see ten softmax scores. The browser sends 784 bytes to the local Python process. The saved MLP runs offline. Use Ctrl+C to stop the server.

## Replay and train

```sh
python demo.py
python train.py mnist
python train.py fashion
```

The replay checks every confusion matrix cell and prints two misclassifications. The first run downloads the [MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) into data/. File checksums catch incomplete downloads. The training commands save new checkpoints and logs in runs/. The original results remain in the root directory. To regenerate charts after both runs, install matplotlib and run `python plot.py runs`.

## Trace a gradient

```python
from avalanche import Tensor
x = Tensor(3.0, True)
a = x * x
loss = a + a * x
loss.backward()
print(x.grad)  # 33.0
```

The two paths through a contribute (1 + 3) × 6. The direct path adds 9. The engine sums all incoming contributions before propagating through each node. Leaf gradients accumulate until zero_grad().

## Project map

- [avalanche.py](avalanche.py) contains Tensor, Linear, ReLU, stable cross-entropy, SGD, Adam, im2col Conv2D, MaxPool2D and bonus single-head self-attention.
- [train.py](train.py) contains dataset loading, model definitions, dropout, checkpoint selection and evaluation.
- [test_engine.py](test_engine.py) runs eight independent tests with NumPy. [tests.log](tests.log) records a run.
- [check_gradients.py](check_gradients.py) is the only file importing PyTorch. Install CPU PyTorch separately and run `python check_gradients.py` to repeat the optional checks. [Recorded results](gradients.txt).
- [Walkthrough.md](Walkthrough.md) has time-coded notes for the narrated video.

The library uses NHWC images, square valid stride-one kernels, fixed 2×2 pooling, and matrix or batched matrix products. Training uses float32. Self-attention is a separately tested layer. No GPU or CIFAR-10 result is claimed.
