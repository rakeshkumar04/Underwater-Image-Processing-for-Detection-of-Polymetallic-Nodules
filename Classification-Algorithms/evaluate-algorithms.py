import os
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, 
    confusion_matrix, 
    accuracy_score, 
    precision_recall_fscore_support
)

from skimage.feature import hog, local_binary_pattern
from skimage.feature import graycomatrix, graycoprops

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

class AdvancedUnderwater2DClassifier:
    def __init__(self, data_dir, image_size=(128, 128)):
        self.data_dir = data_dir
        self.image_size = image_size
        self.categories = ['disturbed', 'ground-nodule', 'low-lit', 'uniform-lit']
        self.results_dir = 'classification-results'
        os.makedirs(self.results_dir, exist_ok=True)
        print(f"[INIT] Initialized classifier with data directory: {data_dir}")
    
    def extract_hybrid_features(self, image):
        """
        Advanced hybrid feature extraction with progress tracking
        """
        start_time = time.time()
        
        print("[FEATURE] Converting image to grayscale...")
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized_image = cv2.resize(gray_image, self.image_size)
        
        print("[FEATURE] Extracting HOG features...")
        hog_features = hog(resized_image, 
                           orientations=9, 
                           pixels_per_cell=(8, 8),
                           cells_per_block=(2, 2), 
                           block_norm='L2-Hys')
        
        print("[FEATURE] Extracting Local Binary Patterns...")
        lbp = local_binary_pattern(resized_image, P=8, R=1, method='uniform')
        lbp_hist, _ = np.histogram(lbp, bins=np.arange(10), density=True)
        
        print("[FEATURE] Extracting GLCM texture features...")
        glcm = graycomatrix(resized_image, 
                            distances=[1], 
                            angles=[0], 
                            levels=256,
                            symmetric=True, 
                            normed=True)
        
        glcm_features = [
            graycoprops(glcm, prop)[0,0]
            for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']
        ]
        
        print("[FEATURE] Extracting color histogram...")
        color_hist = cv2.calcHist([image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        color_hist = cv2.normalize(color_hist, color_hist).flatten()
        
        hybrid_features = np.concatenate([
            hog_features, 
            lbp_hist, 
            glcm_features,
            color_hist
        ])
        
        end_time = time.time()
        print(f"[FEATURE] Feature extraction completed in {end_time - start_time:.2f} seconds")
        
        return hybrid_features
    
    def load_dataset(self):
        features = []
        labels = []
        
        print("[DATASET] Starting dataset loading...")
        total_start_time = time.time()
        
        for category in self.categories:
            category_path = os.path.join(self.data_dir, category)
            label = self.categories.index(category)
            
            print(f"[DATASET] Processing category: {category}")
            category_start_time = time.time()
            
            image_files = os.listdir(category_path)
            for idx, filename in enumerate(image_files, 1):
                img_path = os.path.join(category_path, filename)
                img = cv2.imread(img_path)
                
                if img is not None:
                    print(f"[DATASET] Processing image {idx}/{len(image_files)} in {category}")
                    hybrid_features = self.extract_hybrid_features(img)
                    features.append(hybrid_features)
                    labels.append(label)
            
            category_end_time = time.time()
            print(f"[DATASET] Completed {category} in {category_end_time - category_start_time:.2f} seconds")
        
        total_end_time = time.time()
        print(f"[DATASET] Total dataset loading completed in {total_end_time - total_start_time:.2f} seconds")
        
        return np.array(features), np.array(labels)
    
    def prepare_classifiers(self):
        """Prepare various classifiers for training and evaluation"""
        classifiers = {
            'Support Vector Machine': SVC(kernel='rbf', random_state=42),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'Neural Network': MLPClassifier(max_iter=1000, random_state=42),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Gaussian Naive Bayes': GaussianNB(),
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
        }
        return classifiers
    
    def _visualize_results(self, results):
        """Create performance comparison bar plot"""
        plt.figure(figsize=(12, 6))
        
        classifiers = list(results.keys())
        accuracies = [results[clf]['Accuracy'] for clf in classifiers]
        
        plt.bar(classifiers, accuracies)
        plt.title('Classifier Performance Comparison')
        plt.xlabel('Classifier')
        plt.ylabel('Accuracy')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(self.results_dir, 'classifier_performance.png'))
        plt.close()
    
    def _save_results(self, results):
        """Save classification results to a text file"""
        with open(os.path.join(self.results_dir, 'classification_results.txt'), 'w') as f:
            for name, metrics in results.items():
                f.write(f"{name}:\n")
                for metric, value in metrics.items():
                    f.write(f"  {metric}: {value:.4f}\n")
                f.write("\n")
    
    def train_and_evaluate(self, X, y):
        print("[TRAINING] Preparing data for training...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print("[TRAINING] Scaling features...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        classifiers = self.prepare_classifiers()
        results = {}
        
        for name, clf in classifiers.items():
            print(f"\n[TRAINING] Training {name} classifier...")
            start_time = time.time()
            
            clf.fit(X_train_scaled, y_train)
            
            print(f"[EVALUATION] Evaluating {name}...")
            y_pred = clf.predict(X_test_scaled)
            
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
            
            print(f"[EVALUATION] Performing cross-validation for {name}...")
            cv_scores = cross_val_score(clf, X_train_scaled, y_train, cv=5)
            
            results[name] = {
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1 Score': f1,
                'Cross-Val Mean': cv_scores.mean(),
                'Cross-Val Std': cv_scores.std()
            }
            
            print(f"[VISUALIZATION] Generating confusion matrix for {name}...")
            cm = confusion_matrix(y_test, y_pred)
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', 
                        xticklabels=self.categories, 
                        yticklabels=self.categories)
            plt.title(f'Confusion Matrix - {name}')
            plt.xlabel('Predicted Label')
            plt.ylabel('True Label')
            plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, f'{name.replace(" ", "_")}_confusion_matrix.png'))
            plt.close()
            
            print(f"[SAVING] Saving {name} model...")
            joblib.dump(clf, os.path.join(self.results_dir, f'{name.replace(" ", "_")}_model.joblib'))
            
            end_time = time.time()
            print(f"[TRAINING] {name} training and evaluation completed in {end_time - start_time:.2f} seconds")
        
        print("\n[VISUALIZATION] Creating performance comparison visualizations...")
        self._visualize_results(results)
        self._save_results(results)
        
        return results
    
    def run_analysis(self):
        """
        Comprehensive method to run the entire classification pipeline
        """
        print("[PIPELINE] Starting full classification analysis...")
        
        print("[PIPELINE] Loading and extracting features...")
        X, y = self.load_dataset()
        
        print("[PIPELINE] Training and evaluating classifiers...")
        results = self.train_and_evaluate(X, y)
        
        print("[PIPELINE] Classification analysis complete.")
        return results

def main():
    data_dir = r'C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\Classification-Algorithms\images'  # Update with your data directory path
    print(f"[START] Beginning classification analysis for directory: {data_dir}")
    total_start_time = time.time()
    
    classifier = AdvancedUnderwater2DClassifier(data_dir)
    results = classifier.run_analysis()
    
    print("\nClassification Results Summary:")
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"Accuracy: {metrics['Accuracy']:.4f}")
        print(f"Cross-Val Mean: {metrics['Cross-Val Mean']:.4f}")
    
    total_end_time = time.time()
    print(f"\n[COMPLETE] Total analysis time: {total_end_time - total_start_time:.2f} seconds")

if __name__ == "__main__":
    main()