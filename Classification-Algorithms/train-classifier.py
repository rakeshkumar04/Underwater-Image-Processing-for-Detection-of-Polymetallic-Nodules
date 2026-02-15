import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from skimage.feature import hog
from joblib import dump
import seaborn as sns

script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, 'images')
categories = ['disturbed', 'ground-nodule', 'low-lit', 'uniform-lit']
image_size = (64, 64)

if not os.path.exists(data_dir):
    raise FileNotFoundError(f"The data directory '{data_dir}' does not exist.")

for category in categories:
    category_path = os.path.join(data_dir, category)
    if not os.path.exists(category_path):
        raise FileNotFoundError(f"Category folder '{category}' does not exist in '{data_dir}'.")

features = []
labels = []

for category in categories:
    category_path = os.path.join(data_dir, category)
    label = categories.index(category)
    for filename in os.listdir(category_path):
        img_path = os.path.join(category_path, filename)
        img = cv2.imread(img_path)
        if img is not None:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img_resized = cv2.resize(img_gray, image_size)
            hog_features = hog(img_resized, orientations=9, pixels_per_cell=(8, 8),
                               cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False)
            features.append(hog_features)
            labels.append(label)

features = np.array(features)
labels = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5, 10]
}
grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, refit=True, verbose=2, cv=5)
grid.fit(X_train, y_train)

best_params = grid.best_params_
print(f"Best Parameters: {best_params}")

y_pred = grid.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred, target_names=categories)
conf_matrix = confusion_matrix(y_test, y_pred)

model_filename = 'random_forest_nodule_classifier.joblib'
dump(grid, model_filename)
print(f"Model saved as {model_filename}")

results_dir = 'rf-classifier-results'
os.makedirs(results_dir, exist_ok=True)

with open(os.path.join(results_dir, 'classification_report.txt'), 'w') as f:
    f.write(f"Best Parameters: {best_params}\n")
    f.write(f"Accuracy: {accuracy:.2f}\n")
    f.write("\nClassification Report:\n")
    f.write(classification_rep)

plt.figure(figsize=(8, 6))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', xticklabels=categories, yticklabels=categories)
plt.title('Confusion Matrix')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
conf_matrix_path = os.path.join(results_dir, 'confusion_matrix.png')
plt.savefig(conf_matrix_path)
plt.close()
print(f"Confusion matrix saved as {conf_matrix_path}")

train_acc = grid.best_estimator_.score(X_train, y_train)
test_acc = accuracy

plt.figure(figsize=(6, 4))
plt.bar(['Train Accuracy', 'Test Accuracy'], [train_acc, test_acc], color=['green', 'blue'])
plt.ylim(0, 1)
plt.ylabel('Accuracy')
plt.title('Model Performance')
performance_plot_path = os.path.join(results_dir, 'model_performance.png')
plt.savefig(performance_plot_path)
plt.close()
print(f"Model performance plot saved as {performance_plot_path}")

with open(os.path.join(results_dir, 'parameters.txt'), 'w') as f:
    f.write(f"Best Parameters: {best_params}\n")
    f.write(f"Train Accuracy: {train_acc:.2f}\n")
    f.write(f"Test Accuracy: {test_acc:.2f}\n")

print(f"All results saved in the '{results_dir}' directory.")
