import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the MNIST Dataset automatically from OpenML using liac-arff parser
print("Loading MNIST handwritten digit dataset (70,000 images)...")
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='liac-arff')

# 2. Normalize image pixel values from [0-255] to [0-1] for faster convergence
X = X / 255.0

# 3. Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training images shape: {X_train.shape}")
print(f"Testing images shape: {X_test.shape}")

# 4. Build the Deep Neural Network Architecture
print("Configuring Artificial Neural Network (ANN) architecture...")
mlp = MLPClassifier(
    hidden_layer_sizes=(128,), 
    activation='relu', 
    solver='adam', 
    max_iter=10,        
    random_state=42,
    verbose=True        
)

# 5. Train the Neural Network
print("Training the neural network over iterations...")
mlp.fit(X_train, y_train)

# 6. Evaluate final performance on unseen images
print("\nEvaluating model on test data...")
y_pred = mlp.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)

print(f"\nFinal Test Accuracy: {test_acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))