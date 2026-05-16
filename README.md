# LSTMs for Human Activity Recognition

Human Activity Recognition (HAR) using smartphones dataset and an LSTM RNN. Classifying the type of movement amongst six categories:
- WALKING,
- WALKING_UPSTAIRS,
- WALKING_DOWNSTAIRS,
- SITTING,
- STANDING,
- LAYING.

Compared to a classical approach, using a Recurrent Neural Networks (RNN) with Long Short-Term Memory cells (LSTMs) require no or almost no feature engineering. Data can be fed directly into the neural network which acts like a black box, modeling the problem correctly.

I have used an LSTM on the data to learn (as a cellphone attached on the waist) to recognise the type of activity that the user is doing. The dataset's description goes like this:

> The sensor signals (accelerometer and gyroscope) were pre-processed by applying noise filters and then sampled in fixed‑width sliding windows of 2.56 sec and 50% overlap (128 readings/window). …

That said, I used the almost raw data: only the gravity effect has been filtered out of the accelerometer as a preprocessing step for another 3D feature as an input to help learning.

## What is an RNN?

An RNN takes many input vectors to process them and output other vectors. In our case a **many‑to‑one** architecture is used: we accept time series of feature vectors (one vector per time step) to convert them to a probability vector at the output for classification.

## What is an LSTM?

An LSTM is an improved RNN. It is more complex, but easier to train, avoiding the vanishing gradient problem.

## Results

Scroll on! Nice visuals await.

```python
# All Includes
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf  # Version 1.0.0 (some previous versions are used in past commits)
from sklearn import metrics
import os
```

... (code and training omitted for brevity) ...

## Conclusion

Outstandingly, **the final accuracy is of 91%**! The neural network is almost always able to correctly identify the movement type.

## Improvements

The accuracy can be pushed up to nearly 94% using a deeper LSTM architecture that combines bidirectional RNNs, residual connections, and stacked cells.

## References

- The dataset can be found on the UCI Machine Learning Repository: https://archive.ics.uci.edu/ml/datasets/Human+Activity+Recognition+Using+Smartphones

## Tech Stack

- **Python 3.8**
- **TensorFlow** — Deep learning framework for building the LSTM model
- **NumPy** — Numerical computation
- **Matplotlib** — Visualization of training metrics and confusion matrix
- **Scikit-learn** — Evaluation metrics
- **Jupyter Notebook** — Interactive development environment
- **Docker** — Containerized execution

---

## Developed By

**Swaraj Patil**
- GitHub: [m-swaraj-patil](https://github.com/m-swaraj-patil)
