# inference.py
from ultralytics import YOLO
from pathlib import Path
from PIL import Image
import sys

# ---- EDIT THESE PATHS (absolute) ----
WEIGHTS = r"C:\Users\saipr\Desktop\Defectdetection\best.pt"
VAL_IMAGES_DIR = r"C:\Users\saipr\Desktop\Defectdetection\NEU-DET\validation\images"
# ------------------------------------

# Sanity checks
weights_path = Path(WEIGHTS)
val_dir = Path(VAL_IMAGES_DIR)

if not weights_path.exists():
    print("ERROR: weights not found:", weights_path)
    sys.exit(1)
if not val_dir.exists():
    print("ERROR: validation images folder not found:", val_dir)
    sys.exit(1)

print("Using weights:", weights_path)
print("Running inference on folder:", val_dir)

# Load model
model = YOLO(str(weights_path))

# Batch inference on the whole folder (saves outputs in runs/detect/predict/)
results = model.predict(source=str(val_dir), save=True,conf =0.5,iou=0.4)

# results is a list; save_dir is where images were written
if len(results) == 0:
    print("No results returned.")
    sys.exit(0)

save_dir = Path(results[0].save_dir)
print("✅ Inference completed. Results saved to:", save_dir)

# List some saved output images
saved_images = sorted(save_dir.glob("*.jpg"))
print("Saved images (examples):")
for s in saved_images[:5]:
    print("-", s)

# Try to open the first saved result using PIL (will open default image viewer on Windows)
if saved_images:
    try:
        print("Opening first result:", saved_images[0])
        Image.open(saved_images[0]).show()
    except Exception as e:
        print("Could not open image automatically. Open it manually:", saved_images[0])
        print("Error:", e)

# Show results in notebook / script
for r in results:
    r.show()

    metrics = model.val(data="defect.yaml", conf=0.5)
print(metrics)
