[README (1).md](https://github.com/user-attachments/files/34857712/README.1.md)
# Handwritten Digit Recognition — Neural Network from Scratch

A learning project implementing a fully connected neural network in Python and NumPy to classify handwritten digits from 0 to 9.

**Latest reported validation accuracy: 96.2%** — 962 correct predictions out of 1,000 held-out images.

This README records the concepts, changes, results and debugging discussed while developing `first_neuralnetwork.ipynb`. It is based on the shared code, screenshots and reported results, rather than a fresh execution of the final notebook. The exact settings and random seed of the 96.2% run were not recorded.

## 1. Project overview

The model learns to turn an image into ten probabilities, one for each digit. It uses NumPy for the network calculations rather than a deep-learning framework.

| Component | Purpose |
| --- | --- |
| NumPy (`np`) | Arrays, matrix multiplication and numerical calculations |
| pandas (`pd`) | Loading the CSV dataset |
| Matplotlib (`plt`) | Displaying handwritten images |
| Jupyter notebook in VS Code | Running and explaining the code cell by cell |

`import numpy as np` gives NumPy the nickname `np`. The dot accesses something inside it: `np.sum` adds numbers, `np.sqrt` calculates square roots, and `np.zeros` creates arrays filled with zeros.

## 2. Dataset and preparation

The project uses the Kaggle Digit Recognizer training CSV containing handwritten digit images. Each image is 28 × 28 pixels, flattened into 784 numbers. The first column contains the correct digit, followed by its pixel values.

In the working dataset:

- 42,000 labelled images in total.
- 1,000 images held out as a development/validation set.
- 41,000 images used for training.
- Pixel brightness is scaled from 0–255 to 0–1 by dividing by 255.

The labels stay as integer digits; they are not divided by 255.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv("train.csv")
data = np.array(data)

m, n = data.shape
np.random.shuffle(data)

data_dev = data[:1000].T
Y_dev = data_dev[0]
X_dev = data_dev[1:n] / 255.0

data_train = data[1000:m].T
Y_train = data_train[0]
X_train = data_train[1:n] / 255.0
```

After transposition, each image is a **column**:

| Variable | Meaning | Shape |
| --- | --- | --- |
| `X_train` | Training pixels | (784, 41000) |
| `Y_train` | Correct training digits | (41000,) |
| `X_dev` | Validation pixels | (784, 1000) |
| `Y_dev` | Correct validation digits | (1000,) |

Normalize once when preparing the data. Repeatedly dividing an already-normalized array by 255 makes the inputs much smaller than intended.

### Local file issue

The tutorial path `/kaggle/input/digit-recognizer/train.csv` belonged to the Kaggle environment. It was not a path on the local Mac.

Extract `train.csv.zip` and load the CSV from its actual location. The relative path above works when Python's working directory contains `train.csv`. Opening the CSV in VS Code does not itself load the data into Python.

## 3. Network architecture

The original architecture was **784 → 10 → 10**. The revised architecture is **784 → 64 → 10**.

| Layer | Revised size | Role |
| --- | --- | --- |
| Layer 0: input | 784 values | Supplies the image pixels |
| Layer 1: hidden | 64 neurons | Learns useful combinations of pixels, using ReLU |
| Layer 2: output | 10 neurons | Produces scores for digits 0–9, followed by softmax |

Every hidden neuron receives all 784 pixels. Every output neuron receives all 64 hidden activations. Increasing the hidden layer did not add another layer.

The output remains 10 because there are ten possible digit classes.

## 4. Weights, biases, Z and A

A **weight** multiplies an input, determining its contribution to a neuron. A **bias** is an additional learned value added to that neuron's total.

For a hidden neuron:

```text
Z = pixel_1 × weight_1 + ... + pixel_784 × weight_784 + bias
A = ReLU(Z)
```

- **Z** is the weighted sum plus bias, before activation.
- **A** is the result after activation.
- **Y** contains the correct labels.
- **W/w** contains the weights.
- **b** contains the biases.

Each neuron has its own weights and one bias. Weights do not overwrite the original image pixels.

| Parameter | Original shape | Revised shape |
| --- | --- | --- |
| `w1`: input → hidden | (10, 784) | (64, 784) |
| `b1`: hidden biases | (10, 1) | (64, 1) |
| `w2`: hidden → output | (10, 10) | (10, 64) |
| `b2`: output biases | (10, 1) | (10, 1) |

The original network has **7,960 trainable parameters**; the revised network has **50,890**.

Weights and biases are **parameters**, learned during training. Hidden-layer size, learning rate and training limit are **hyperparameters**, chosen by the developer.

## 5. Forward propagation and prediction

Forward propagation calculates the prediction from the pixels:

```python
def relu(Z):
    return np.maximum(0, Z)

def softmax(Z):
    shifted = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(shifted)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)

def forward_prop(w1, b1, w2, b2, X):
    Z1 = w1.dot(X) + b1
    A1 = relu(Z1)

    Z2 = w2.dot(A1) + b2
    A2 = softmax(Z2)

    return Z1, A1, Z2, A2

def get_predictions(A2):
    return np.argmax(A2, axis=0)

def make_predictions(X, w1, b1, w2, b2):
    _, _, _, A2 = forward_prop(w1, b1, w2, b2, X)
    return get_predictions(A2)
```

For one image, the revised network produces 64 hidden activations and 10 output probabilities. Those probabilities **are A2**; softmax does not create a separate additional layer of ten answers.

`argmax` returns the index of the largest probability. An index of 6 means the predicted digit is 6. It does not return the probability itself.

### Activation functions discussed

| Function | Behaviour | Typical role |
| --- | --- | --- |
| ReLU | Negative totals become 0; positive totals remain unchanged | Hidden layers |
| Sigmoid | Maps a score between 0 and 1 | Binary classification output |
| Tanh | Maps a score between −1 and 1 | Some hidden/recurrent layers |
| Softmax | Converts a group of scores into probabilities summing to 1 | Multiclass output |

ReLU acts on **each neuron's total**, not on individual pixels. Zero does not preserve how negative that total was. Negative values are not inherently useless; ReLU is a design choice.

Nonlinear activation functions let a network learn relationships that a stack of weighted sums alone cannot represent.

## 6. How learning works

1. Run forward propagation to calculate predictions.
2. Compare predictions with the correct labels.
3. Use backpropagation to calculate gradients.
4. Use gradient descent to adjust weights and biases.
5. Repeat.

**One-hot encoding** represents the correct digit as a vector of ten entries: one entry is 1, and the others are 0. For digit 4, the fifth entry is 1 because indexing starts at 0.

A **loss** measures prediction error. With softmax and cross-entropy, the output gradient used here is:

```python
dZ2 = A2 - one_hot_y
```

Backpropagation uses the chain rule to work backward through the network and calculate how the loss changes with each parameter. Gradient descent then applies the updates:

```text
new weight = old weight − learning_rate × weight_gradient
new bias   = old bias   − learning_rate × bias_gradient
```

The learning rate is `alpha`. Too large a rate can overshoot useful values and cause oscillation or divergence; too small a rate can make progress slow.

The hidden activations do not become “more real.” Training changes the weights so the activations become more useful for distinguishing digits.

## 7. Changes made to improve the model

### A. Correcting the initial random-weight choice

The early implementation used `np.random.randn(...) - 0.5`, whereas the followed tutorial used `np.random.rand(...) - 0.5`.

| Expression | Distribution |
| --- | --- |
| `rand(...)` | Uniform between 0 and 1 |
| `rand(...) - 0.5` | Uniform between −0.5 and 0.5 |
| `randn(...)` | Normal distribution, mean 0, standard deviation 1 |
| `randn(...) - 0.5` | Normal distribution shifted to mean −0.5 |

Changing to the tutorial's `rand(...) - 0.5` was followed by a reported increase from roughly 9% to 83%.

A plausible explanation is that the negative shift in the original weights made many ReLU totals negative, limiting useful activity and gradients. The initialization also changed the spread of weights. These explanations were not isolated experimentally.

**Randn is not inherently bad.** Its scale and centring matter. Random weights are generated at initialization; training subsequently adjusts them.

### B. Training for longer

A run with 2,000 iterations reached a reported **90.7% training accuracy**.

In this full-batch implementation, each iteration processes the entire training set, so one iteration corresponds to one epoch.

The original `gradient_descent` calls `init_params()` at its beginning. Calling it again starts a new network; it does not continue the previous run.

### C. Increasing the hidden layer from 10 to 64

More hidden neurons provide more capacity to learn useful pixel combinations. Each of the 64 neurons still receives all 784 pixels.

This can improve performance but does not guarantee an improvement. It also increases computation and the number of parameters.

### D. Using scaled random weights and zero biases

The revised initialization is:

```python
def init_params():
    w1 = np.random.randn(64, 784) * np.sqrt(2 / 784)
    b1 = np.zeros((64, 1))

    w2 = np.random.randn(10, 64) * np.sqrt(2 / 64)
    b2 = np.zeros((10, 1))

    return w1, b1, w2, b2
```

The scaling makes initial weights smaller according to how many inputs a neuron receives. The first-layer scaling is He initialization, suited to ReLU. The suggested code also uses that scale for the output weights.

Biases start at zero but remain trainable. Random weights already make the neurons different.

### E. Fixing the bias gradients

The earlier code used:

```python
db1 = np.sum(dZ1) / m
db2 = np.sum(dZ2) / m
```

This collapses all neurons and images into one scalar per layer, giving every bias in that layer the same adjustment.

The correction is:

```python
db1 = np.sum(dZ1, axis=1, keepdims=True) / m
db2 = np.sum(dZ2, axis=1, keepdims=True) / m
```

Each row represents a neuron, and each column an image. Summing across columns gives each neuron its own average adjustment. Keeping the dimensions preserves shapes (64, 1) and (10, 1).

The shared tutorial also contained the scalar-sum calculation. It was therefore a shared implementation issue, not a difference explaining the earliest accuracy discrepancy.

### F. Stabilizing softmax

The original softmax directly calculated exponentials of the scores. Large scores can overflow.

The revised version subtracts the largest score in each image's column before exponentiation. For example:

```text
[1000, 1002, 1005] becomes [-5, -3, 0]
```

Subtracting the same number from all scores preserves their softmax probabilities mathematically. This improves numerical stability; it does not inherently increase accuracy when the original calculation is already numerically safe.

The optimization changes did **not** change the discussed learning rate of 0.1.

## 8. Results and what can be concluded

| Stage | Reported result | Interpretation |
| --- | --- | --- |
| Early initialization | About 9% | Poor initial training result |
| After switching to tutorial initialization | About 83% | Improvement observed after the change |
| Longer training: 2,000 iterations | 90.7% | Training accuracy |
| Latest validation evaluation | **96.2%** | 962/1,000 held-out images correct |

These were development observations, not a controlled comparison with a fixed random seed and split. The exact iteration count and all executed edits behind the latest result were not independently verified.

Training and validation accuracy measure different datasets. The earlier 90.7% training result and latest 96.2% validation result should not be presented as a direct, controlled improvement of 5.5 percentage points.

The changes were discussed and applied during the same development process. Their individual contributions were not measured separately.

## 9. Evaluation and displaying images

Evaluate the held-out set with the trained parameters:

```python
dev_predictions = make_predictions(X_dev, w1, b1, w2, b2)
accuracy = np.mean(dev_predictions == Y_dev)
print(f"Validation accuracy: {accuracy * 100:.2f}%")
```

`np.float64(0.114)` means 11.4% accuracy represented as a NumPy number; it is not an exception.

Use the same lowercase `w1` and `w2` returned by training. Python treats `W1` and `w1` as different variables. Mixing old uppercase weights with newly trained lowercase weights was a suspected cause of an earlier all-one prediction result, but was not confirmed.

Display training examples:

```python
def test_predictions(index, w1, b1, w2, b2):
    current_image = X_train[:, index, None]
    prediction = make_predictions(current_image, w1, b1, w2, b2)
    label = Y_train[index]

    print("Image index:", index)
    print("Prediction:", prediction)
    print("Label:", label)

    plt.imshow(current_image.reshape(28, 28), cmap="gray")
    plt.show()

for index in range(25, 30):
    test_predictions(index, w1, b1, w2, b2)
```

This displays positions 25–29. The end of a Python range is excluded. Positions identify images, not digit classes.

Testing images does not update the weights. A loop does not make the model less accurate. A small selection may contain several difficult images and give a misleading impression of overall performance.

These displayed examples come from the training set; use the validation evaluation above to assess held-out performance. A prediction label alone does not show the model's confidence.

## 10. Early stopping and overfitting

We discussed stopping when validation accuracy stops improving:

- Check validation accuracy every 50 iterations.
- Save a copy of the best weights and biases.
- Stop after 10 checks without a new best score: 500 iterations without improvement.
- Keep a maximum iteration limit as a safety cap.
- Return the best saved parameters rather than necessarily the final ones.

This is a practical plateau rule, not proof that no future improvement is possible. Early stopping was discussed; its use in the 96.2% run was not confirmed.

**Overfitting** means fitting the training set increasingly well while performance on unseen data worsens. Oscillation instead refers to updates bouncing around during optimization.

Since the validation set guides model choices, it is not an untouched final test set. A separate test set would be needed for a final evaluation independent of those choices.

## 11. Debugging lessons

| Problem | Cause and correction |
| --- | --- |
| FileNotFoundError | A Kaggle path was used locally; use the actual CSV path |
| Function takes 6 arguments but 8 were given | Function definition and call did not match |
| `get_predictions` missing four arguments | Keep `get_predictions(A2)` separate from `make_predictions(X, w1, b1, w2, b2)` |
| `np.zeros(64, 1)` fails | Shape must be a tuple: `np.zeros((64, 1))`; otherwise 1 is interpreted as the data-type argument |
| Shapes (64, 10) and (64, 41000) do not align | Output weights must have shape (10, 64) |
| Output bias has 64 entries | There are only 10 output neurons; use (10, 1) |
| Editing a function has no effect | Rerun its definition cell before calling it |
| Repeated image of an 8 | The loop called `test_predictions(11, ...)` every time; pass `index` instead |
| Unexpected results from capitalized names | Python variable names are case-sensitive |
| Large printed arrays | The earlier `get_accuracy` printed predictions and labels; printing is separate from the accuracy calculation |

A function's `return` sends its results back to the caller. It is different from `print`, which displays information.

## 12. Running and documenting experiments

1. Load the CSV and prepare the split once.
2. Run the initialization, activation, forward propagation, backpropagation and update definitions.
3. Run the prediction and training definitions.
4. Start training with the intended iteration limit and learning rate.
5. Evaluate using the returned lowercase parameters.
6. Record validation accuracy and inspect a selection of predictions.

An example call using the original four-argument training function is:

```python
w1, b1, w2, b2 = gradient_descent(X_train, Y_train, 2000, 0.1)
```

This is an example, not a claim that these exact settings produced 96.2%.

For future comparisons, keep the data split fixed and record the seed, hidden size, initialization, learning rate, actual iterations, training accuracy and validation accuracy. Change one setting at a time where practical. Setting `np.random.seed(42)` before shuffling and initialization can help reproduce a future run; it does not recreate the earlier unseeded result.

## 13. Git and GitHub

Git tracks versions of code; GitHub hosts repositories online.

Save the notebook before uploading it. Include this `README.md` alongside `first_neuralnetwork.ipynb` in the repository. A commit records a version of the project. Keep the large CSV/ZIP separate from the code and explain which dataset is required.

The work followed a GitHub tutorial. Add its exact repository URL and any required attribution before publishing; the source URL was not supplied in the discussion.

## 14. Current status

- Revised architecture: 784 inputs, 64 ReLU hidden neurons, 10 softmax outputs.
- Latest reported validation accuracy: **96.2%**.
- Numerical stability and bias-gradient corrections documented.
- Dimension errors and repeated-image loop issue resolved in the shared code.
- Final-run seed, iteration count and exact executed notebook state still need to be recorded for reproducibility.

