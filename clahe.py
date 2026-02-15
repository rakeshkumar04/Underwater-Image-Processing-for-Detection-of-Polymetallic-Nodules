import os
import cv2
import numpy as np

def enhance_image(input_image_path, output_image_path):
    
    img = cv2.imread(input_image_path)
    
    if img is None:
        print(f"Could not read image: {input_image_path}")
        return
    
    
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab)
    
    
    l, a, b = cv2.split(lab)
    
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    
    
    enhanced_lab = cv2.merge((cl, a, b))
    
   
    enhanced_img = cv2.cvtColor(enhanced_lab, cv2.COLOR_Lab2BGR)
    
    
    enhanced_img[:, :, 0] = cv2.equalizeHist(enhanced_img[:, :, 0])  
    enhanced_img[:, :, 1] = cv2.equalizeHist(enhanced_img[:, :, 1])  
    enhanced_img[:, :, 2] = cv2.equalizeHist(enhanced_img[:, :, 2])  

    
    alpha = 1.2  
    beta = 20    
    enhanced_img = cv2.convertScaleAbs(enhanced_img, alpha=alpha, beta=beta)

    
    denoised_img = cv2.fastNlMeansDenoisingColored(enhanced_img, None, 10, 10, 7, 21)

    
    cv2.imwrite(output_image_path, denoised_img)
    print(f'Enhanced image saved: {output_image_path}')



input_image_path = r"low-lit-sample.jpeg"
output_image_path = r"clahe_test.jpeg"

enhance_image(input_image_path, output_image_path)