import tensorflow as tf
import numpy as np
import cv2
import os
from matplotlib import pyplot as plt
from reportlab.platypus import SimpleDocTemplate, Image, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

model = tf.keras.models.load_model(r"C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\ENHANCEMENT-VISUALIZATION\enhancement_model.keras")

output_dir = r"C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\ENHANCEMENT-VISUALIZATION\enhancement_outputs"
os.makedirs(output_dir, exist_ok=True)

def preprocess_image(image_path, target_size):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img / 255.0 
    return np.expand_dims(img, axis=0), (img * 255).astype(np.uint8)

def save_feature_maps(feature_map, layer_name, index):
    combined_map = np.mean(feature_map, axis=-1) 
    combined_map = (combined_map - np.min(combined_map)) / (np.max(combined_map) - np.min(combined_map)) 
    combined_map = (combined_map * 255).astype(np.uint8) 
    file_path = os.path.join(output_dir, f"layer_{index}_{layer_name}.jpg")
    cv2.imwrite(file_path, combined_map)
    return file_path

def apply_heatmap(original_img, feature_map):
    feature_map = cv2.normalize(feature_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8) 
    heatmap = cv2.applyColorMap(feature_map, cv2.COLORMAP_JET)
    heatmap = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    original_img = cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR) 
    combined = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)
    return combined

def generate_pdf_report(input_image_path, output_images):
    doc = SimpleDocTemplate(r"C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\ENHANCEMENT-VISUALIZATION\enhancement_outputs\Enhancement_Report.pdf")
    styles = getSampleStyleSheet()
    elements = [Paragraph("Image Enhancement Report", styles["Title"]), Spacer(1, 20)]

    elements.append(Paragraph("Input Image", styles["Heading2"]))
    elements.append(Image(input_image_path, width=400, height=300))
    elements.append(Spacer(1, 20))

    for i, (layer_name, feature_map_path, heatmap_path) in enumerate(output_images):
        elements.append(Paragraph(f"Layer {i + 1}: {layer_name}", styles["Heading2"]))
        elements.append(Image(feature_map_path, width=400, height=300))
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(f"Heatmap: {layer_name}", styles["Heading3"]))
        elements.append(Image(heatmap_path, width=400, height=300))
        elements.append(Spacer(1, 20))

    doc.build(elements)

def main():
    input_image_path = r"C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\ENHANCEMENT-VISUALIZATION\low-lit.jpeg"
    input_image, original_img = preprocess_image(input_image_path, (model.input_shape[1], model.input_shape[2]))

    intermediate_layer_model = tf.keras.Model(
        inputs=model.input,
        outputs=[layer.output for layer in model.layers]
    )
    intermediate_outputs = intermediate_layer_model.predict(input_image)

    output_images = []

    for i, output in enumerate(intermediate_outputs):
        if len(output.shape) == 4:  
            layer_name = model.layers[i].name
            feature_map = output[0] 

            feature_map_path = save_feature_maps(feature_map, layer_name, i)

            combined_map = np.mean(feature_map, axis=-1)  
            heatmap = apply_heatmap(original_img, combined_map)
            heatmap_path = os.path.join(output_dir, f"heatmap_layer_{i}_{layer_name}.jpg")
            cv2.imwrite(heatmap_path, heatmap)

            output_images.append((layer_name, feature_map_path, heatmap_path))

    generate_pdf_report(input_image_path, output_images)
    print("Enhancement report generated: Enhancement_Report.pdf")

if __name__ == "__main__":
    main()
