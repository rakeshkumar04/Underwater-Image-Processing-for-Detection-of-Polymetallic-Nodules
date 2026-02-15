import os
import cv2
import numpy as np
import time  

def generate_poorlit(input_folder, output_folder):
    count = 0
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    start_time = time.time()
    
    for filename in os.listdir(input_folder):
        if filename.endswith('.jpeg'):
            img_path = os.path.join(input_folder, filename)
            img = cv2.imread(img_path)
            
            if img is None:
                print(f"Could not read image: {img_path}")
                continue
            
            img_float = img.astype(np.float32) / 255.0
            
            brightness_factor = 0.3 
            dark_img = img_float * brightness_factor 
            
            blue_tint = np.zeros_like(dark_img)
            blue_tint[:, :, 0] = dark_img[:, :, 0]   
            blue_tint[:, :, 1] = dark_img[:, :, 1] * 0.1  
            blue_tint[:, :, 2] = dark_img[:, :, 2] * 0.1 
            
            underwater_img = dark_img * 0.5 + blue_tint * 0.5  
            underwater_img = np.clip(underwater_img, 0, 1) 
            
            noise = 0.02 * np.random.normal(0, 1, underwater_img.shape) 
            underwater_img += noise  
            underwater_img = np.clip(underwater_img, 0, 1)  
            poorly_lit_img = (underwater_img * 255).astype(np.uint8)
            
            output_file_name = os.path.join(output_folder, filename)
            cv2.imwrite(output_file_name, poorly_lit_img)

            count = count + 1

            print(f'Image {count} is generated\n')
    
    end_time = time.time()
    
    duration = end_time - start_time
    print(f'{count} Poorly lit images generated and saved with original filenames in JPEG format.')
    print(f'Time taken: {duration:.2f} seconds')

input_folder = "sample-uniform" 
output_folder = "sample-poor" 

generate_poorlit(input_folder, output_folder)