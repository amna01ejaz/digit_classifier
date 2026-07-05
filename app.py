import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

# 1. Load the MNIST Dataset automatically
print("🔄 Loading MNIST handwritten digit dataset...")
mnist = tf.keras.datasets.mnist
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# 2. Normalize image pixel values from [0-255] to [0-1] for faster training
X_train, X_test = X_train / 255.0, X_test / 255.0

print(f"📊 Training images shape: {X_train.shape}")
print(f"📊 Testing images shape: {X_test.shape}")

# 3. Build the Artificial Neural Network (ANN) Architecture
print("🏗️ Building the Neural Network layers...")
model = models.Sequential([
    # Flatten the 28x28 images into a single 784-pixel row vector
    layers.Flatten(input_shape=(28, 28)),
    
    # Hidden Layer: 128 neurons utilizing the ReLU activation function
    layers.Dense(128, activation='relu'),
    
    # Dropout layer to prevent overfitting by randomly turning off 20% of neurons
    layers.Dropout(0.2),
    
    # Output Layer: 10 neurons corresponding to digits 0-9 (using Softmax for probabilities)
    layers.Dense(10, activation='softmax')
])

# 4. Compile the Model
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 5. Train the Neural Network
print("🤖 Training the model over 5 epochs...")
history = model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))

# 6. Evaluate final performance on unseen images
print("\n📈 Evaluating model on test data...")
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=2)
print(f"\nFinal Test Accuracy: {test_acc:.4f}")