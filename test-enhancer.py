import tensorflow as tf
import cv2
import numpy as np
import matplotlib.pyplot as plt

enhancement_model = tf.keras.models.load_model('enhancement_model.keras')

low_lit_image = cv2.imread('low-lit.jpeg')
low_lit_image = cv2.cvtColor(low_lit_image, cv2.COLOR_BGR2RGB)  
input_image = cv2.resize(low_lit_image, (256, 256))  
input_image_normalized = input_image / 255.0  
input_image_batch = np.expand_dims(input_image_normalized, axis=0)  

enhanced_image = enhancement_model.predict(input_image_batch)[0]  
enhanced_image = np.clip(enhanced_image, 0, 1) 
enhanced_image = (enhanced_image * 255).astype(np.uint8)

def compute_histogram(image):
    if len(image.shape) == 3:  
        colors = ('r', 'g', 'b')
        histogram = {}
        for i, color in enumerate(colors):
            histogram[color] = cv2.calcHist([image], [i], None, [256], [0, 256])
        return histogram
    else:  
        return {'gray': cv2.calcHist([image], [0], None, [256], [0, 256])}

low_lit_hist = compute_histogram(low_lit_image)
enhanced_hist = compute_histogram(enhanced_image)

def plot_image_and_histogram(image, histogram, title, ax_image, ax_hist):
    ax_image.imshow(image)
    ax_image.axis('off')
    ax_image.set_title(title)
    
    for color, hist in histogram.items():
        ax_hist.plot(hist, color=color)
    ax_hist.set_xlim([0, 256])
    ax_hist.set_title(f'{title} Histogram')
    ax_hist.set_xlabel('Pixel Intensity')
    ax_hist.set_ylabel('Frequency')

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

plot_image_and_histogram(low_lit_image, low_lit_hist, "Low-Lit Image", axes[0, 0], axes[0, 1])

plot_image_and_histogram(enhanced_image, enhanced_hist, "Enhanced Image", axes[1, 0], axes[1, 1])

plt.tight_layout()
plt.show()
