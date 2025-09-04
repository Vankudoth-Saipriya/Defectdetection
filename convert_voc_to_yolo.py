import os
import xml.etree.ElementTree as ET

# Paths
dataset_path = "NEU-DET"
sets = ["train", "validation"]

# Classes in NEU-DET dataset
classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

def convert(size, box):
    """
    Convert VOC bbox to YOLO format
    size: (width, height)
    box: (xmin, xmax, ymin, ymax)
    """
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    x = (box[0] + box[1]) / 2.0 - 1
    y = (box[2] + box[3]) / 2.0 - 1
    w = box[1] - box[0]
    h = box[3] - box[2]
    x = x * dw
    w = w * dw
    y = y * dh
    h = h * dh
    return (x, y, w, h)

def convert_annotation(set_name, image_id):
    in_file = open(f"{dataset_path}/{set_name}/annotations/{image_id}.xml", encoding="utf-8")
    out_file = open(f"{dataset_path}/{set_name}/labels/{image_id}.txt", "w")

    tree = ET.parse(in_file)
    root = tree.getroot()
    size = root.find("size")
    w = int(size.find("width").text)
    h = int(size.find("height").text)

    for obj in root.iter("object"):
        cls = obj.find("name").text
        if cls not in classes:
            continue
        cls_id = classes.index(cls)
        xmlbox = obj.find("bndbox")
        b = (float(xmlbox.find("xmin").text), float(xmlbox.find("xmax").text),
             float(xmlbox.find("ymin").text), float(xmlbox.find("ymax").text))
        bb = convert((w, h), b)
        out_file.write(f"{cls_id} " + " ".join([str(a) for a in bb]) + "\n")

for set_name in sets:
    labels_dir = f"{dataset_path}/{set_name}/labels"
    if not os.path.exists(labels_dir):
        os.makedirs(labels_dir)

    image_ids = [f.split(".")[0] for f in os.listdir(f"{dataset_path}/{set_name}/annotations") if f.endswith(".xml")]
    for image_id in image_ids:
        convert_annotation(set_name, image_id)

print("Conversion completed! YOLO format labels are saved in labels/ folders.")
