import os

label_dir = r"C:\Users\Rakesh Kumar R\Desktop\final_year_project\Nodule Detection\dataset\labels\val"  # Update with your path

for filename in os.listdir(label_dir):
    if filename.endswith(".txt"):
        file_path = os.path.join(label_dir, filename)
        with open(file_path, "r") as f:
            lines = f.readlines()
        
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            class_id = int(parts[0])
            
            # Convert 15 → 0 (Nodule), 16 → 1 (Fish)
            if class_id == 15:
                parts[0] = "0"
            elif class_id == 16:
                parts[0] = "1"
            else:
                print(f"Warning: Unexpected class {class_id} in {filename}, skipping.")
                continue  # Skip lines with unexpected class labels
            
            new_lines.append(" ".join(parts))
        
        # Overwrite the file with updated class indices
        with open(file_path, "w") as f:
            f.write("\n".join(new_lines))
        
        print(f"Updated {filename}")

print("Label conversion completed.")
