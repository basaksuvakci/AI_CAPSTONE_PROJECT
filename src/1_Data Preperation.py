#AI CAPSTONE 1

import io
import contextlib
import os
import numpy as np
import matplotlib.pyplot as plt
import skillsnetwork

from PIL import Image
import asyncio

captured_output = io.StringIO()
with contextlib.redirect_stdout(captured_output):
    # Place any code here whose output you want to capture
    pass  # Remove or replace this line with actual code

output_text = captured_output.getvalue()
lines = output_text.splitlines()
output_last_10_lines = '\n'.join(lines[-10:])
if "error" in output_last_10_lines.lower():
    print("Library installation failed!")
    print("--- Error Details ---")
    print(output_last_10_lines)
else:
    print("Library installation was successful, let's proceed ahead")


# --- Download and extract dataset ---
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/5vTzHBmQUaRNJQe5szCyKw/images-dataSAT.tar"
extraction_path = "."

async def main():
    await skillsnetwork.prepare(url=url, path=extraction_path, overwrite=True)

import tempfile

# Force skillsnetwork to use a valid Windows temp dir
os.environ["TMP"] = tempfile.gettempdir()
os.environ["TEMP"] = tempfile.gettempdir()

# Also create C:\tmp fallback if needed
if not os.path.exists("C:\\tmp"):
    os.makedirs("C:\\tmp")

# Run the async function properly
asyncio.run(main())

# Define directories
extract_dir = "."

base_dir = os.path.join(extract_dir, 'images_dataSAT')
dir_non_agri = os.path.join(base_dir, 'class_0_non_agri')
dir_agri = os.path.join(base_dir, 'class_1_agri')

non_agri = os.scandir(dir_non_agri)
# print first 5 file paths
non_agri = os.scandir(dir_non_agri)
print("\nFirst 5 files in 'class_0_non_agri':")
for i, entry in enumerate(non_agri):
    if i >= 5:
        break
    print(entry.path)

# --- Load a single image ---
# Reset iterator (scandir is consumed once iterated)
non_agri = os.scandir(dir_non_agri)
file_entry = next(non_agri)  # Get first file
image_path = file_entry.path

print("\nSelected file:", image_path)
print("Does the file exist?", os.path.isfile(image_path))

# Read the image
image_data = plt.imread(image_path)

# Show dimensions
print("Image shape (height, width, channels):", image_data.shape)

# Optional: Display the image
plt.imshow(image_data)
plt.title(f"Sample Image: {os.path.basename(image_path)}")
plt.axis("off")
plt.show()

non_agri_images = []
for file_name in non_agri:
    if os.path.isfile(file_name):
        image_name = str(file_name).split("'")[1]
        image_data = plt.imread(os.path.join(dir_non_agri, image_name))
        non_agri_images.append(image_data)
    
non_agri_images = np.array(non_agri_images)

non_agri_images = os.listdir(dir_non_agri)
# print first 5 file paths
non_agri_images[:5]

non_agri_images.sort()

# print first 5 file paths
non_agri_images[:5]

image_data = Image.open(os.path.join(dir_non_agri, non_agri_images[0]))

image_data

plt.imshow(image_data)

non_agri_images_paths = [os.path.join(dir_non_agri, image) for image in non_agri_images]
#print first five paths
non_agri_images_paths[:5]

len(non_agri_images_paths)

n_images = 4
for image_path in non_agri_images[:n_images]:
    print(image_path)
    image_data = Image.open(os.path.join(dir_non_agri, image_path))
    plt.imshow(image_data)
    plt.show()

agri_images_paths = []
for image in os.listdir(dir_agri):
    agri_images_paths.append(os.path.join(dir_agri, image))

agri_images_paths.sort()

print(len(agri_images_paths))

n_images = 4
for image_path in agri_images_paths[:n_images]:
    print(image_path)
    image_data = Image.open(image_path)
    plt.imshow(image_data)
    plt.show()
