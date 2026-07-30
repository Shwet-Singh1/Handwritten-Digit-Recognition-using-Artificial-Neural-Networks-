# Assignment 8 – Handwritten Digit Recognition using Artificial Neural Networks (ANN)

## Objective
Build an Artificial Neural Network (ANN) using TensorFlow/Keras to classify handwritten digits (0–9) from the MNIST dataset, simulating an automated postal code digit recognition system.

## Dataset Link
- **MNIST Handwritten Digits Dataset (Kaggle):** https://www.kaggle.com/datasets/oddrationale/mnist-in-csv
- Files used: `mnist_train.csv`, `mnist_test.csv` (each row = 1 label column + 784 pixel columns representing a 28x28 grayscale image)
- ⚠️ Dataset files are **not included** in this repository — download them from the Kaggle link above and place them in the project root before running the notebook.

## Libraries Used
- `pandas` – data loading and exploration
- `numpy` – numerical operations
- `matplotlib` / `seaborn` – visualization
- `scikit-learn` – train/test split, confusion matrix, classification report
- `tensorflow` / `keras` – building and training the ANN

## Methodology
1. **Data Understanding:** Loaded the dataset with Pandas, inspected records, identified input features (784 pixels) and target (digit label 0–9), visualized a sample digit.
2. **Data Preprocessing:** Checked for missing values, separated features/target, normalized pixel values to [0, 1], split data into 80% train / 20% test, and one-hot encoded the labels.
3. **Model Development:** Built a fully connected ANN (784 → 128 → 64 → 10) with ReLU activations in hidden layers and Softmax in the output layer, compiled with Adam optimizer and categorical crossentropy loss, and trained for 10 epochs.
4. **Model Evaluation:** Evaluated test accuracy, generated a confusion matrix and classification report, and plotted accuracy/loss vs. epoch curves.
5. **Conclusion:** Summarized findings, the role of hidden layers, and Deep Learning's advantages/limitations vs. traditional ML.

## Model Architecture
| Layer | Neurons | Activation |
|---|---|---|
| Input | 784 | – |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Output | 10 | Softmax |

**Optimizer:** Adam | **Loss:** Categorical Crossentropy | **Metric:** Accuracy | **Epochs:** 10

## Results
- Test Accuracy: *(see notebook output after running on the actual dataset)*
- Confusion Matrix and Classification Report: available in `Assignment-8.ipynb`
- Accuracy vs Epoch and Loss vs Epoch graphs: available in `Assignment-8.ipynb`

## Conclusion
A simple ANN with two hidden layers classifies MNIST handwritten digits with high accuracy after just 10 epochs. Hidden layers allow the network to learn increasingly abstract features from raw pixels, and Deep Learning's key advantage over traditional ML is automatic feature extraction (no manual feature engineering needed). A limitation of ANNs, however, is that they ignore spatial structure in images, which CNNs handle more effectively.

## How to Run
1. Clone this repository.
2. Download `mnist_train.csv` and `mnist_test.csv` from the [Kaggle dataset link](https://www.kaggle.com/datasets/oddrationale/mnist-in-csv) and place them in the repo root.
3. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn tensorflow`
4. Open and run `Assignment-8.ipynb` cell by cell (e.g., via Jupyter Notebook or Google Colab).
