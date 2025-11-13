import os
from PIL import Image

in_dir = os.getcwd()
out_dir = 'pngs'
os.makedirs(out_dir, exist_ok=True)

for name in os.listdir(in_dir):
    if name.lower().endswith(('.tif', '.tiff')):
        in_path = os.path.join(in_dir, name)
        out_path = os.path.join(out_dir, os.path.splitext(name)[0] + '.png')
        with Image.open(in_path) as img:
            img = img.convert('RGB')   # or 'RGBA' if you want to preserve alpha and it's present
            img.save(out_path, 'PNG')