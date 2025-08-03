import os
import numpy as np
import cv2
import sklearn
import tensorflow
import matplotlib
import numpy

from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt


# Function to load and preprocess images
def load_and_preprocess_images(image_dir, img_size):
    data = []
    labels = []
    for label in ['with_mask', 'without_mask']:
        path = os.path.join(image_dir, label)
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            image = load_img(img_path, target_size=img_size)
            image = img_to_array(image)
            image = preprocess_input(image)
            data.append(image)
            labels.append(0 if label == 'with_mask' else 1)
    return np.array(data), np.array(labels)

# Paths and parameters
image_dir = '/content/drive/MyDrive/dataset'  # Update this with the actual path
img_size = (224, 224)  # MobileNetV2 expects 224x224 images
batch_size = 32


# Load and preprocess images
data, labels = load_and_preprocess_images(image_dir, img_size)

# Split the dataset
trainX, testX, trainY, testY = train_test_split(data, labels, test_size=0.2, stratify=labels, random_state=42)

# Data augmentation
train_aug = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)

test_aug = ImageDataGenerator()

# Create the train and test generators
train_generator = train_aug.flow(trainX, trainY, batch_size=batch_size)
test_generator = test_aug.flow(testX, testY, batch_size=batch_size)

# Example: How to use MobileNetV2 with these generators
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze the base model

model = Sequential([
    base_model,
    GlobalAveragePooling2D(),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])1

# Train the model
model.fit(train_generator, validation_data=test_generator, epochs=10)

def display_predictions(images, labels, predictions, img_size):
    num_plots = min(len(images), 25)  # Limit to 25 plots
    plt.figure(figsize=(12, 12))
    for i in range(num_plots):
        image = images[i]
        label = labels[i]
        prediction = predictions[i]

        # Rescale image to original size for visualization
        image = (image + 1) * 127.5
        image = image.astype(np.uint8)

        # Define the color based on prediction
        color = (0, 255, 0) if prediction < 0.5 else (255, 0, 0)  # Green for with_mask, Red for without_mask

        # Draw the rectangle on the image
        cv2.rectangle(image, (0, 0), (img_size[0] - 1, img_size[1] - 1), color, 2)

        plt.subplot(5, 5, i + 1)
        plt.imshow(image)
        plt.axis('off')
        plt.title('With Mask' if label == 0 else 'Without Mask')

    plt.tight_layout()  # Adjust layout to prevent overlap
    plt.show()

    # Make predictions on the test set
predictions = model.predict(testX)

# Display the predictions
display_predictions(testX, testY, predictions, img_size)