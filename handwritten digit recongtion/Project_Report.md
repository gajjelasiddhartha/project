# Handwritten Digit Recognition Using K-Nearest Neighbors (KNN)

## 1. Introduction
Handwritten digit recognition is the ability of a computer to receive handwritten input from sources such as paper documents, photographs, touch-screens and other devices and interpret the intelligible handwritten digits. It is a vital task in the field of computer vision and machine learning.

### Real-world Applications:
- **Bank Cheque Processing**: Reading amounts and account numbers.
- **Postal Systems**: Automatically reading zip codes on envelopes.
- **Form Data Entry**: Digitizing handwritten forms.

## 2. Objective
The primary objective of this project is to build a machine learning model that can correctly classify images of handwritten digits (0-9) using the **K-Nearest Neighbors (KNN)** algorithm.

## 3. Dataset
We use the **MNIST (Modified National Institute of Standards and Technology)** dataset, which is the "Hello World" of computer vision.

- **Size**: 70,000 images of handwritten digits.
- **Resolution**: Each image is 28x28 pixels grayscale.
- **Features**: 784 pixel values (0-255) per image.
- **Labels**: Digits from 0 to 9.

## 4. Algorithm Description: K-Nearest Neighbors (KNN)
KNN is a simple, supervised machine learning algorithm that can be used for classification.

- **How it works**: To classify a new data point, the algorithm looks at the 'K' closest labeled data points in the training set.
- **Distance Metric**: It typically uses **Euclidean Distance** to measure similarity between images (vectors of pixel intensities).
    $$ d(p, q) = \sqrt{\sum (p_i - q_i)^2} $$
- **Role of K**: 
    - Small K (e.g., 1): Sensitive to noise.
    - Large K: Smoother decision boundary but may lose detail.
    - We typically choose an odd number (e.g., K=3) to avoid ties.

## 5. System Architecture
The pipeline of the project is as follows:

1. **Input**: Raw image of a handwritten digit (28x28 pixels).
2. **Preprocessing**: 
    - Flatten the 2D image into a 1D vector of 784 values.
    - Normalize pixel values (scale from 0-255 to 0-1).
3. **Training**: Store the training data (KNN is a "lazy learner").
4. **Classification**:
    - Calculate distance from the test image to all training images.
    - Find the K nearest neighbors.
    - Vote for the most common class.
5. **Output**: The predicted digit (0-9).

## 6. Implementation Using Python

**Key Libraries:**
- `scikit-learn`: For the KNN algorithm and dataset loading.
- `numpy`: For numerical operations on arrays.
- `matplotlib`: For visualizing the digits and results.

**Code Structure:**
1. **Load Data**: Fetch MNIST data using `sklearn.datasets`.
2. **Train-Test Split**: Divide data into training (for the model to learn) and testing (to evaluate performance) sets.
3. **Model Training**: Initialize `KNeighborsClassifier` and fit it to the data.
4. **Prediction**: Predict labels for the test set.

## 7. Results
The model assumes the following performance metrics (based on typical runs):

- **Accuracy**: Typically between **95% and 97%** on the MNIST dataset with KNN given sufficient training data.
- **Confusion Matrix**: Shows which digits are most often confused (e.g., confusing 1 with 7, or 3 with 8).

*(Run `main.py` to see the exact accuracy and generated plots)*

## 8. Advantages and Limitations

**Advantages:**
- Simple to understand and implement.
- No training period (lazy learning) - fast to "train".
- Very effective for the MNIST dataset.

**Limitations:**
- **Slow at prediction time**: Must calculate distance to *all* training points.
- **Memory Intensive**: Must store the entire training dataset.
- Sensitive to outliers and noise.

## 9. Conclusion & Future Enhancements
We successfully implemented a digit recognition system using KNN. While accurate, it can be slow for real-time applications with large datasets.

**Future Enhancements:**
- **Use CNNs (Convolutional Neural Networks)**: Deep learning models like LeNet or custom CNNs can achieve >99% accuracy and are faster at prediction time.
- **Real-time Interface**: Build a GUI where users can draw a digit and get an instant prediction.
