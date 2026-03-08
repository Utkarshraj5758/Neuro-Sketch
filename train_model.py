import tensorflow as tf
from tensorflow.keras import layers, models
import os

print("TensorFlow Version:", tf.__version__)

# 1. Load MNIST Data
print("Loading MNIST dataset...")
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Preprocess the data
# Normalize pixel values to be between 0 and 1
# Reshape to include the color channel dimension (28x28x1)
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255
test_images = test_images.reshape((10000, 28, 28, 1)).astype('float32') / 255

# 2. Build the CNN Model
print("Building CNN model...")
model = models.Sequential()

# Convolutional Base
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.25))

# Dense Head
model.add(layers.Flatten())
model.add(layers.Dense(128, activation='relu'))
model.add(layers.Dropout(0.5))
model.add(layers.Dense(10, activation='softmax'))

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 3. Train the Model
print("Training model... (This may take a minute or two)")
# We use 10 epochs for high accuracy
history = model.fit(train_images, train_labels, epochs=10, 
                    validation_data=(test_images, test_labels),
                    batch_size=128)

# 4. Evaluate the Model
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f"\nFinal Test Accuracy: {test_acc*100:.2f}%")

# 5. Save the Model
print("\nSaving model to disk...")
model_path = "digit_recognizer.h5"
model.save(model_path)
print(f"Saved raw model to {model_path}")

print("\nTo convert this for the web, run the following in your terminal:")
print(f"tensorflowjs_converter --input_format keras {model_path} web_model")
