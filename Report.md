# Avalanche | How close did NumPy get to PyTorch?

**Accuracy matched on all 20,000 predictions using identical weights.** On the recorded CPU run, Avalanche took **19.7% less time** than PyTorch for the MLP gradient check and **17.8% more time** for the CNN check.

| Test set | Avalanche accuracy | PyTorch accuracy¹ | Accuracy gap | Avalanche time² | PyTorch time² |
|---|---:|---:|---:|---:|---:|
| MNIST · MLP | 98.22% | 98.22% | 0.00 pp | 2.52 ms | 3.14 ms |
| Fashion-MNIST · CNN | 91.38% | 91.38% | 0.00 pp | 22.40 ms | 19.01 ms |

¹ Avalanche trained both models from scratch. The project restricts PyTorch to gradient checks, so the reference graph used the same saved weights with dropout disabled. The accuracy gap in percentage points measures agreement on the official test sets. Independent PyTorch training accuracy and end-to-end training speed were outside this comparison.

² Median CPU time per 100 images, including input conversion, forward pass, loss, backward pass and output conversion. Each model had five warm-up passes per implementation followed by 100 paired batches in alternating order. Comparisons and optimizer updates were excluded. Percent differences use the [unrounded timings](gradients.txt) relative to PyTorch. Shared CPU load can change the numbers.

## Why the results differ

Both models rely on matrix multiplication. The CNN also packs each image into 676 overlapping patches of nine pixels each. That intermediate array adds memory traffic. Profiling patch extraction separately would help establish how much it contributes to the CNN timing gap.

Every parameter gradient passed the numerical comparison. The largest absolute differences were **2.38 × 10⁻⁷** for MNIST and **1.49 × 10⁻⁶** for Fashion-MNIST. The [checker](check_gradients.py) used absolute tolerance 0.00002 and relative tolerance 0.0001.

## Training and errors

Both NumPy runs used seed 42, Adam, batches of up to 128, 25% hidden dropout and 14 epochs. For each dataset, 55,000 images supplied training updates and 5,000 selected the best checkpoint. Each official test set contained 10,000 images.

| Model | Parameters | Selected epoch | Validation | Test correct | Target |
|---|---:|---:|---:|---:|---:|
| [MLP](mnist.csv) | 203,530 | 12 | 98.66% | 9,822 | 97% |
| [CNN](fashion.csv) | 261,122 | 13 | 92.00% | 9,138 | 90% |

The [digit model](mnist_confusion.csv) classified 11 fours as nines. In the [clothing model](fashion_confusion.csv), confusion between shirts and T-shirts accounted for 201 of 862 errors (23.3%). A useful next experiment would test whether a second convolution block reduces these errors on validation images.

![Training loss and accuracy curves for both models](curves.png)

## Reproduce the comparison

Run `python -m unittest -v` for the eight NumPy tests, `python demo.py` to verify both confusion matrices and `python check_gradients.py` with CPU PyTorch installed to repeat the comparison. The checker also verifies the bonus self-attention layer and max-pooling tie handling.

Recorded environment · AMD EPYC 9V74 · Python 3.12 · NumPy 2.3.5 · PyTorch 2.16.0+cpu · one thread requested for OpenBLAS and PyTorch.
