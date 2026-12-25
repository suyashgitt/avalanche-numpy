# Avalanche | Experiment report

**Both models cleared their targets.** The MLP made 178 errors on 10,000 handwritten digits. The CNN made 862 errors on 10,000 clothing images. Both were trained from random initialization using the same NumPy engine.

## Experimental design

For each dataset, the first 55,000 training images supplied updates. The last 5,000 supplied validation scores. The earliest epoch with maximum validation accuracy was selected before scoring the official test split. Both runs used seed 42, batches of up to 128, input scaling (pixel / 255 − 0.3) × 3, He initialization, 25% hidden dropout and Adam. Learning rates were 0.001 for epochs 1–6, 0.00035 for 7–10 and 0.00012 for 11–14.

| Model | Parameters | Best epoch | Validation | Test | Sum of epoch times |
|---|---:|---:|---:|---:|---:|
| 784 → 256 ReLU → 10 | 203,530 | 12 | 98.66% | 98.22% | 20.58 s |
| 12 filters → pool → ReLU → 128 ReLU → 10 | 261,122 | 13 | 92.00% | 91.38% | 177.30 s |

Epoch times include validation and exclude downloads, checkpoint writes and final testing. The two runs overlapped on a shared CPU. Training accuracy uses dropout and changing weights, so it can fall below validation accuracy. See [digit logs](mnist.csv), [clothing logs](fashion.csv) and [curves](curves.png).

## How close was PyTorch?

The brief restricts PyTorch to gradient checking. The reference graph therefore uses the same frozen NumPy weights, with dropout disabled. The table reports predictions observed during these checks and the time to compute gradients. Independent PyTorch training accuracy and training speed remain unmeasured.

| Gradient check | NumPy / PyTorch accuracy | Largest absolute parameter gradient difference | NumPy / PyTorch median |
|---|---:|---:|---:|
| MNIST | 98.22% / 98.22% | 2.38 × 10⁻⁷ | 2.52 / 3.14 ms |
| Fashion-MNIST | 91.38% / 91.38% | 1.49 × 10⁻⁶ | 22.40 / 19.01 ms |

Prediction disagreements were zero across 20,000 examples. Each check used 5 warmups and 100 batches of 100 test images, alternating execution order. Timing includes input conversion, forward pass, loss, backward and output conversion. It excludes comparisons and optimizer updates. The checker requests one OpenBLAS thread and one PyTorch CPU thread. Environment was Python 3.12, NumPy 2.3.5, PyTorch 2.16.0+cpu and AMD EPYC 9V74. These are single-run measurements on shared hardware.

The MLP check took about 20% less time in NumPy. The CNN check took about 18% longer. Each 28×28 image produces 676 overlapping windows. Packing those windows creates a 676 × 9 matrix per image and adds memory traffic. A useful next experiment would profile patch packing separately from matrix multiplication.

## Error analysis

The [digit matrix](mnist_confusion.csv) shows 11 fours classified as nines. Test image 740 received 54.9% for nine and 45.0% for four. In the [clothing matrix](fashion_confusion.csv), T-shirt/top and shirt accounted for 201 mistakes in the two directions, or 23.3% of all CNN errors. A follow-up experiment could test a second convolution block on the validation split to see whether larger spatial patterns help. Matrix rows are true classes and columns are predictions in dataset index order.

## Bonus and verification

The standalone attention layer computes softmax(QKᵀ / √d)V. It reuses batched multiplication, transposition and broadcast reduction. Central finite differences checked all 24 input components in a small example. The separate PyTorch check compared the input and six parameter gradients, with maximum absolute difference 2.37 × 10⁻⁸. Other tests cover shared branches, accumulation, broadcast reduction, overlapping windows, pooling ties, extreme logits, optimizer updates and upstream gradient requirements.
