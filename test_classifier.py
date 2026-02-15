import cv2
import numpy as np
from joblib import load
from skimage.feature import hog

model_filename = 'lighting_classifier.joblib'
print(f"Loading classifier from {model_filename}...")
try:
    classifier = load(model_filename)
    print("Classifier loaded successfully.")
except FileNotFoundError:
    print(f"Error: Model file {model_filename} not found.")
    exit()

test_image_path = 'uniform-lit-sample.jpeg'  
print(f"Loading test image from {test_image_path}...")

image_size = (64, 64)

test_img = cv2.imread(test_image_path)
if test_img is None:
    print(f"Error: Test image not found at {test_image_path}. Please check the path.")
    exit()
else:
    print("Test image loaded successfully.")

print("Preprocessing test image...")
test_img_gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
test_img_resized = cv2.resize(test_img_gray, image_size)
hog_features = hog(test_img_resized, orientations=9, pixels_per_cell=(8, 8),
                   cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False).reshape(1, -1)
print("Feature extraction complete.")

print("Predicting the label...")
predicted_label = classifier.predict(hog_features)[0]
label_name = 'low-lit' if predicted_label == 0 else 'uniform-lit'
print(f"The predicted label for the test image is: {label_name}")

cv2.waitKey(0)
cv2.destroyAllWindows()