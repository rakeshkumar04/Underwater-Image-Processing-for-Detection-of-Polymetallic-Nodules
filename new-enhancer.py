import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, UpSampling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint
import matplotlib.pyplot as plt
import json

low_lit_dir = r'C:\Users\Rakesh Kumar R\Desktop\final_year_project\Project\codebase\main\low-lit'
uniform_lit_dir = r'C:\Users\Rakesh Kumar R\Desktop\final_year_project\Project\codebase\main\uniform-lit'

image_size = (256, 256)  
batch_size = 8
epochs = 50
results_dir = 'enhancement_results'
os.makedirs(results_dir, exist_ok=True)

def load_images(directory, size):
    images = []
    print(f"Loading images from {directory}...")
    for filename in os.listdir(directory):
        img_path = os.path.join(directory, filename)
        img = cv2.imread(img_path)
        if img is not None:
            try:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, size)
                img = img / 255.0
                images.append(img)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        else:
            print(f"Warning: Could not load image {img_path}")
    print(f"Completed loading {len(images)} images from {directory}")
    return np.array(images)

print("Starting to load images...")
low_lit_images = load_images(low_lit_dir, image_size)
uniform_lit_images = load_images(uniform_lit_dir, image_size)

def build_enhancement_model(input_shape):
    inputs = Input(shape=input_shape)

    conv1 = Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
    pool1 = MaxPooling2D((2, 2))(conv1)
    conv2 = Conv2D(128, (3, 3), activation='relu', padding='same')(pool1)
    pool2 = MaxPooling2D((2, 2))(conv2)

    conv3 = Conv2D(256, (3, 3), activation='relu', padding='same')(pool2)

    up1 = UpSampling2D((2, 2))(conv3)
    deconv1 = Conv2D(128, (3, 3), activation='relu', padding='same')(up1)
    up2 = UpSampling2D((2, 2))(deconv1)
    deconv2 = Conv2D(64, (3, 3), activation='relu', padding='same')(up2)

    outputs = Conv2D(3, (3, 3), activation='sigmoid', padding='same')(deconv2)

    model = Model(inputs, outputs)
    return model

input_shape = (image_size[0], image_size[1], 3)
model = build_enhancement_model(input_shape)
model.compile(optimizer=Adam(learning_rate=0.001), loss='mean_squared_error')
model.summary()

checkpoint_path = os.path.join(results_dir, 'enhancement_model.keras')
checkpoint = ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_loss', mode='min')
history = model.fit(
    low_lit_images, uniform_lit_images,
    batch_size=batch_size,
    epochs=epochs,
    validation_split=0.2,
    callbacks=[checkpoint]
)

history_path = os.path.join(results_dir, 'training_history.json')
with open(history_path, 'w') as f:
    json.dump(history.history, f)

plt.figure()
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss Over Epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
loss_graph_path = os.path.join(results_dir, 'loss_graph.png')
plt.savefig(loss_graph_path)
plt.close()

metrics_summary_path = os.path.join(results_dir, 'metrics_summary.txt')
with open(metrics_summary_path, 'w') as f:
    f.write(f"Final Training Loss: {history.history['loss'][-1]:.4f}\n")
    f.write(f"Final Validation Loss: {history.history['val_loss'][-1]:.4f}\n")
    f.write(f"Model saved to: {checkpoint_path}\n")

print(f"Training complete. Results saved in '{results_dir}'")
