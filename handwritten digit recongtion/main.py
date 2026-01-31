"""
Handwritten Digit Recognition Using K-Nearest Neighbors (KNN)

This script implements a machine learning model to recognize handwritten digits
from the MNIST dataset using the K-Nearest Neighbors algorithm.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import time

def load_data():
    """
    Loads the MNIST dataset from OpenML.
    Returns X (features) and y (labels).
    """
    print("Loading MNIST dataset... (this might take a minute)")
    # Load 70,000 images of 28x28 pixels
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='auto')
    X = mnist.data
    y = mnist.target.astype(int)
    print(f"Dataset loaded. Features shape: {X.shape}, Labels shape: {y.shape}")
    return X, y

def visualize_sample(X, y):
    """
    Visualizes a few random samples from the dataset.
    """
    plt.figure(figsize=(10, 4))
    for index, image_index in enumerate(np.random.randint(0, len(X), 5)):
        plt.subplot(1, 5, index + 1)
        plt.imshow(X[image_index].reshape(28, 28), cmap='gray')
        plt.title(f"Label: {y[image_index]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

def train_knn(X_train, y_train, k=3):
    """
    Trains the KNN classifier.
    """
    print(f"Training KNN classifier with k={k}...")
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    print("Training complete.")
    return knn

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and prints metrics.
    """
    print("Predicting on test set...")
    start_time = time.time()
    y_pred = model.predict(X_test)
    end_time = time.time()
    print(f"Prediction took {end_time - start_time:.2f} seconds.")

    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc * 100:.2f}%")
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return y_pred

def visualize_predictions(X_test, y_test, y_pred):
    """
    Shows some test images with their predicted and actual labels.
    """
    plt.figure(figsize=(12, 6))
    indices = np.random.choice(len(X_test), 10, replace=False)
    
    for i, idx in enumerate(indices):
        plt.subplot(2, 5, i + 1)
        image = X_test[idx].reshape(28, 28)
        color = 'green' if y_test[idx] == y_pred[idx] else 'red'
        plt.imshow(image, cmap='gray')
        plt.title(f"Pred: {y_pred[idx]}\nTrue: {y_test[idx]}", color=color)
        plt.axis('off')
    
    plt.suptitle("Model Predictions (Green: Correct, Red: Incorrect)")
    plt.tight_layout()
    plt.savefig('predictions.png')
    print("Saved predictions.png")
    # plt.show()

if __name__ == "__main__":
    # 1. Load Data
    X, y = load_data()
    
    # 2. Visualize Data
    # visualize_sample(X, y) # Uncomment to see raw data

    # 3. Preprocessing & Split
    # Scaling the pixel values to 0-1 range (standard for image data)
    X = X / 255.0
    
    # Using a smaller subset for speed in this demonstration if needed.
    # For full accuracy, you can increase train_size (e.g., 60000)
    # MNIST has 70k total. Let's use 10k for training and 2k for testing to keep it snappy.
    print("Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # To speed up for the user demo, let's limit the training set size
    # Comment these lines out for full dataset training (may take a long time)
    train_limit = 5000
    test_limit = 1000
    print(f"Limiting (for speed) to {train_limit} training samples and {test_limit} testing samples.")
    X_train = X_train[:train_limit]
    y_train = y_train[:train_limit]
    X_test = X_test[:test_limit]
    y_test = y_test[:test_limit]

    # 4. Train Model
    k_value = 3
    knn_model = train_knn(X_train, y_train, k=k_value)

    # 5. Evaluate Model
    y_pred = evaluate_model(knn_model, X_test, y_test)

    # 6. Visualize Results
    visualize_predictions(X_test, y_test, y_pred)
