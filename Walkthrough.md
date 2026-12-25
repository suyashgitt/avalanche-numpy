# Avalanche | Demo notes

## 00:00  What happens inside backward()?

Follow a gradient from one number to a trained image classifier. Both models learned using NumPy alone.

## 00:15  One value, two paths

The square appears twice. Its gradient needs both contributions. Missing either branch changes the answer.

## 00:30  Where does 33 come from?

Start at the output with gradient one. Add the direct path to the path through the square.

## 00:45  Tracing the graph

This pseudocode shows the traversal. Each edge stores a function that converts an incoming gradient into a parent gradient.

## 01:00  Undoing a broadcast

One bias vector is shared by 128 images. Summing their contributions restores the original parameter shape.

## 01:15  A stable loss at extreme scores

Subtract the largest score before exponentiation. Compute the loss in log space to avoid taking the log of a rounded zero.

## 01:30  A single update

SGD follows the gradient directly. Both training runs use Adam, which tracks moving averages of gradients and squared gradients.

## 01:45  Choosing the checkpoint

Each run saves the first checkpoint with the highest validation score. Dropout switches off for validation and testing.

## 02:00  The MNIST classifier

The MLP has 203,530 trainable numbers. Each hidden unit can combine information from anywhere in the image.

## 02:15  MNIST  ·  epoch 12 selected

Loss fell from 0.347 to 0.032. The best validation accuracy was 98.66%. The checkpoint got 9,822 test digits right.

## 02:30  A four that looks like a nine

The top two scores are close. This is one of eleven test fours predicted as nines. The image comes from test index 740.

## 02:45  Preserving spatial structure

Twelve learned filters scan local patches. Each filter reuses the same nine weights across the entire image.

## 03:00  Turning patches into rows

The im2col operation packs windows into a matrix. NumPy can now compute every filter response with one matrix multiplication.

## 03:15  Routing gradients back

Only the winning location receives the gradient. During convolution backward, overlapping patches add their contributions.

## 03:30  Fashion-MNIST  ·  epoch 13 selected

The best validation score was 92%. On the test split, 9,138 classifications were correct, clearing the target by 138 images.

## 03:45  Where the CNN struggles

The model confused T-shirts with shirts 105 times and made the reverse mistake 96 times. Together they explain 201 of 862 errors.

## 04:00  Checking every parameter

The separate PyTorch checker uses the saved weights. Both implementations agreed on every predicted class during gradient checks.

## 04:15  How long does one check take?

These CPU timings cover forward and backward together. Packing convolution patches costs memory. The CNN took longer than PyTorch here.

## 04:30  Attention uses the same engine

Each token mixes information from other tokens. Finite differences and PyTorch both check this standalone layer. It was separate from image training.

## 04:45  Verify the results yourself

The demo reloads both checkpoints and checks all 200 confusion matrix cells. Fresh training writes to runs so the submitted results stay intact.
