import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import mean_squared_error as mse
from skimage.metrics import normalized_root_mse as nrmse
from scipy.stats import pearsonr

def evaluate_image_enhancement(original_image, low_lit_image, enhanced_image, method_name):
    """
    Comprehensive evaluation of image enhancement methods.
    
    Args:
        original_image: Original underwater image
        low_lit_image: Low-lit version of the original image
        enhanced_image: Image enhanced by a specific method
        method_name: Name of the enhancement method (e.g., 'CLAHE', 'CNN')
    
    Returns:
        Dictionary of comprehensive image quality metrics
    """
    if original_image is None or enhanced_image is None:
        print(f"Error: Images for {method_name} method could not be processed.")
        return None
    
    gray_original = cv2.cvtColor(original_image, cv2.COLOR_BGR2GRAY)
    gray_low_lit = cv2.cvtColor(low_lit_image, cv2.COLOR_BGR2GRAY)
    gray_enhanced = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)
    
    metrics = {
        'PSNR': psnr(gray_original, gray_enhanced),
        'SSIM': ssim(gray_original, gray_enhanced, data_range=gray_original.max() - gray_original.min()),
        'MSE': mse(gray_original, gray_enhanced),
        'NRMSE': nrmse(gray_original, gray_enhanced)
    }
    
    hist_original = cv2.calcHist([gray_original], [0], None, [256], [0, 256])
    hist_enhanced = cv2.calcHist([gray_enhanced], [0], None, [256], [0, 256])
    metrics['Histogram_Correlation'] = pearsonr(hist_original.flatten(), hist_enhanced.flatten())[0]
    
    metrics['Contrast_Enhancement_Ratio'] = np.std(gray_enhanced) / np.std(gray_low_lit)
    
    return metrics

def visualize_comparison(original, low_lit, clahe, cnn):
    """
    Create comprehensive visualization of image enhancement results.
    
    Args:
        original: Original underwater image
        low_lit: Low-lit image
        clahe: CLAHE enhanced image
        cnn: CNN enhanced image
    """
    plt.figure(figsize=(20, 5))
    
    plt.subplot(1, 4, 1)
    plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 4, 2)
    plt.imshow(cv2.cvtColor(low_lit, cv2.COLOR_BGR2RGB))
    plt.title('Low-Lit Image')
    plt.axis('off')
    
    plt.subplot(1, 4, 3)
    plt.imshow(cv2.cvtColor(clahe, cv2.COLOR_BGR2RGB))
    plt.title('CLAHE Enhanced')
    plt.axis('off')
    
    plt.subplot(1, 4, 4)
    plt.imshow(cv2.cvtColor(cnn, cv2.COLOR_BGR2RGB))
    plt.title('CNN Enhanced')
    plt.axis('off')
    
    plt.tight_layout()
    plt.show()

def plot_performance_metrics(clahe_metrics, cnn_metrics):
    """
    Create detailed bar plots comparing enhancement methods.
    
    Args:
        clahe_metrics: Metrics for CLAHE method
        cnn_metrics: Metrics for CNN method
    """
    metrics_to_plot = ['PSNR', 'SSIM', 'Histogram_Correlation', 'Contrast_Enhancement_Ratio']
    
    plt.figure(figsize=(12, 6))
    x = np.arange(len(metrics_to_plot))
    width = 0.35
    
    plt.bar(x - width/2, [clahe_metrics[metric] for metric in metrics_to_plot], width, label='CLAHE', color='blue', alpha=0.7)
    plt.bar(x + width/2, [cnn_metrics[metric] for metric in metrics_to_plot], width, label='CNN', color='red', alpha=0.7)
    
    plt.xlabel('Performance Metrics')
    plt.ylabel('Metric Values')
    plt.title('Image Enhancement Method Comparison')
    plt.xticks(x, metrics_to_plot)
    plt.legend()
    
    plt.tight_layout()
    plt.show()

def compare_enhancement_methods(original_path, low_lit_path, clahe_path, cnn_path):
    """
    Comprehensive comparison of image enhancement methods.
    
    Args:
        original_path: Path to original image
        low_lit_path: Path to low-lit image
        clahe_path: Path to CLAHE enhanced image
        cnn_path: Path to CNN enhanced image
    """
    original_image = cv2.imread(original_path)
    low_lit_image = cv2.imread(low_lit_path)
    clahe_image = cv2.imread(clahe_path)
    cnn_image = cv2.imread(cnn_path)
    
    if any(img is None for img in [original_image, low_lit_image, clahe_image, cnn_image]):
        print("Error: One or more images could not be loaded.")
        return
    
    clahe_metrics = evaluate_image_enhancement(original_image, low_lit_image, clahe_image, 'CLAHE')
    cnn_metrics = evaluate_image_enhancement(original_image, low_lit_image, cnn_image, 'CNN')
    
    print("CLAHE Metrics:")
    for metric, value in clahe_metrics.items():
        print(f"{metric}: {value}")
    
    print("\nCNN Metrics:")
    for metric, value in cnn_metrics.items():
        print(f"{metric}: {value}")
    
    visualize_comparison(original_image, low_lit_image, clahe_image, cnn_image)
    plot_performance_metrics(clahe_metrics, cnn_metrics)
    
    print("\nPerformance Comparison:")
    for metric in clahe_metrics.keys():
        comparison = "CNN" if cnn_metrics[metric] > clahe_metrics[metric] else "CLAHE"
        print(f"{metric}: {comparison} performs better")

compare_enhancement_methods(
    r'C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\CLAHE-CNN-Comparison\original-image.jpeg', 
    r'C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\CLAHE-CNN-Comparison\low-lit.jpeg', 
    r'C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\CLAHE-CNN-Comparison\clahe_image.jpeg', 
    r'C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\CLAHE-CNN-Comparison\enhanced_image.jpeg'
)