import cv2
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model('enhancement_model.keras')
print("Model loaded successfully.")

def enhance_image(image_path, model):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image {image_path}")
        return
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb / 255.0  
    
    input_img = cv2.resize(img_normalized, (256, 256))
    input_img = np.expand_dims(input_img, axis=0)  

    print("Enhancing image...")
    enhanced_img = model.predict(input_img)[0]  
    enhanced_img = cv2.resize(enhanced_img, (img.shape[1], img.shape[0]))  
    enhanced_img = (enhanced_img * 255).astype(np.uint8)  

    enhanced_img_bgr = cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR)

    return enhanced_img_bgr

test_image_path = 'low-lit.jpeg'
enhanced_image = enhance_image(test_image_path, model)

if enhanced_image is not None:
    output_path = 'enhanced_image.jpeg'
    cv2.imwrite(output_path, enhanced_image)
    print(f"Enhanced image saved to {output_path}")
    
    cv2.waitKey(0)
    cv2.destroyAllWindows()
