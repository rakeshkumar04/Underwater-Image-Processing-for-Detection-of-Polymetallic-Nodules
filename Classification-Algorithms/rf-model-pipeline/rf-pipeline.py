import os
import shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import cv2
from skimage.feature import hog
from joblib import load
import time
from tensorflow.keras.models import load_model


rf_model_path = r"C:\Users\Rakesh Kumar R\Desktop\final_year_project\First-Review\random_forest_nodule_classifier.joblib"
rf_model = load(rf_model_path)  

enhancer_model_path = r"C:\Users\Rakesh Kumar R\Desktop\final_year_project\pipeline\enhancement_model.keras"
enhancer_model = load_model(enhancer_model_path)


image_size = (64, 64)  
categories = ['disturbed', 'ground-nodule', 'low-lit', 'uniform-lit']
enhanced_folder = 'enhanced-images'


def extract_hog_features(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized_image = cv2.resize(gray_image, image_size)
    hog_features = hog(resized_image, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False)
    return np.array(hog_features).reshape(1, -1)


def classify_and_process_images(source_folder, progress_label, summary_label, animation_label):
    start_time = time.time()

    try:
        for category in categories:
            os.makedirs(category, exist_ok=True)
        os.makedirs(enhanced_folder, exist_ok=True)

        image_count = {cat: 0 for cat in categories}
        image_count['enhanced'] = 0

        total_files = len(os.listdir(source_folder))
        processed_files = 0

        for file in os.listdir(source_folder):
            file_path = os.path.join(source_folder, file)
            if not os.path.isfile(file_path):
                continue

            img = cv2.imread(file_path)
            if img is None:
                print(f"Skipped: {file} (not an image)")
                continue

            hog_features = extract_hog_features(img)
            label_index = rf_model.predict(hog_features)[0] 
            dest_folder = categories[label_index]

            shutil.move(file_path, os.path.join(dest_folder, file))
            image_count[dest_folder] += 1

            if dest_folder == 'low-lit':
                original_size = img.shape[:2]  
                low_lit_image = cv2.resize(img, (256, 256)) / 255.0
                low_lit_image = np.expand_dims(low_lit_image, axis=0)
                enhanced_image = enhancer_model.predict(low_lit_image)[0]
                enhanced_image = (enhanced_image * 255).astype(np.uint8)
                enhanced_image = cv2.resize(enhanced_image, (original_size[1], original_size[0]))  
                enhanced_image_path = os.path.join(enhanced_folder, file)
                cv2.imwrite(enhanced_image_path, enhanced_image)
                image_count['enhanced'] += 1

            processed_files += 1
            progress_percentage = int((processed_files / total_files) * 100)
            progress_label.config(text=f"Processing: {progress_percentage}% ({processed_files}/{total_files} files)")

            summary_text = "\n".join([f"{cat}: {image_count[cat]}" for cat in categories] + [f"Enhanced: {image_count['enhanced']}"])
            summary_label.config(text=summary_text)

            animation_label.config(text="Processing...")
            root.after(100, animation_label.config, {"text": "Processing."})
            root.after(200, animation_label.config, {"text": "Processing.."})
            root.after(300, animation_label.config, {"text": "Processing..."})

        end_time = time.time()
        elapsed_time = round(end_time - start_time, 2)

        messagebox.showinfo("Classification Complete", f"Image Processing Completed in {elapsed_time} seconds.\n\nSummary:\n{summary_text}")

    except Exception as e:
        messagebox.showerror("Error", f"An error occurred: {e}")


def select_folder(progress_label, summary_label, animation_label):
    folder_path = filedialog.askdirectory()
    if not folder_path:
        messagebox.showwarning("No Folder Selected", "Please select a valid folder.")
        return
    classify_and_process_images(folder_path, progress_label, summary_label, animation_label)


def create_ui():
    global root
    root = tk.Tk()
    root.title("Image Classification and Enhancement Software")
    root.geometry("1000x600")
    root.resizable(False, False)

    header_frame = ttk.Frame(root, padding=10)
    header_frame.pack(fill="x", pady=(10, 0))
    header_label = ttk.Label(header_frame, text="Image Classification and Enhancement Software", font=("Helvetica", 24, "bold"), anchor="center")
    header_label.pack()

    content_frame = ttk.Frame(root, padding=30)
    content_frame.pack(fill="both", expand=True)

    description_label = ttk.Label(content_frame, text="Select the source-database folder for processing", font=("Helvetica", 16))
    description_label.pack(pady=(0, 20))

    progress_label = ttk.Label(content_frame, text="", font=("Helvetica", 14))
    progress_label.pack(pady=(0, 10))

    summary_label = ttk.Label(content_frame, text="", font=("Helvetica", 14), anchor="w", justify="left")
    summary_label.pack(pady=(10, 20))

    animation_label = ttk.Label(content_frame, text="Processing...", font=("Helvetica", 16, "italic"))
    animation_label.pack(pady=(10, 20))

    select_button = ttk.Button(content_frame, text="Select Folder", command=lambda: select_folder(progress_label, summary_label, animation_label))
    select_button.pack(pady=20)

    footer_frame = ttk.Frame(root, padding=10)
    footer_frame.pack(fill="x", pady=(10, 0))
    footer_label = ttk.Label(footer_frame, text="Final Year Project", font=("Helvetica", 12), anchor="center")
    footer_label.pack()

    root.mainloop()


if __name__ == "__main__":
    create_ui()
