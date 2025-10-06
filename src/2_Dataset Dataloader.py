# AI CAPSTONE 2 edited by chatgpt
# Data Loading and Augmentation Using PyTorch

import os
import numpy as np
import matplotlib.pyplot as plt
import skillsnetwork
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, datasets

import asyncio
import tarfile
import httpx
from pathlib import Path

# Directory to extract data
extract_dir = "."

# Dataset URL
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/4Z1fwRR295-1O3PMQBH6Dg/images-dataSAT.tar"

# --- Check permissions for extraction ---
def check_skillnetwork_extraction(extract_dir):
    symlink_test = os.path.join(extract_dir, "symlink_test")
    if not os.path.exists(symlink_test):
        os.symlink(os.path.join(os.sep, "tmp"), symlink_test) 
        print("Write permissions available for downloading and extracting the dataset tar file")
    os.unlink(symlink_test)


# --- Manual dataset download + extraction ---
async def download_tar_dataset(url, tar_path, extract_dir):
    if not os.path.exists(tar_path):
        try:
            print(f"⬇️ Downloading from {url}...")
            async with httpx.AsyncClient() as client:
                response = await client.get(url, follow_redirects=True)
                response.raise_for_status()
                with open(tar_path, "wb") as f:
                    f.write(response.content)
            print(f"✅ Successfully downloaded '{tar_path}'.")
        except Exception as download_err:
            print(f"An error occurred during download: {download_err}")
            return
    else:
        print(f"Dataset tar file already exists at: {tar_path}")
    
    with tarfile.open(tar_path, 'r:*') as tar_ref:
        tar_ref.extractall(path=extract_dir)
    print(f"📂 Successfully extracted to '{extract_dir}'.")


# --- Main async function for dataset preparation ---
async def prepare_dataset():
    try:
        check_skillnetwork_extraction(extract_dir)
        await skillsnetwork.prepare(url=url, path=extract_dir, overwrite=True)
    except Exception as e:
        print(f"⚠️ Primary method failed: {e}")
        print("Falling back to manual download + extraction...")

        file_name = Path(url).name
        tar_path = os.path.join(extract_dir, file_name)
        await download_tar_dataset(url, tar_path, extract_dir)


# Run the async preparation
asyncio.run(prepare_dataset())


# --- Define dataset directories ---
base_dir = os.path.join(extract_dir, 'images_dataSAT')
dir_non_agri = os.path.join(base_dir, 'class_0_non_agri')
dir_agri = os.path.join(base_dir, 'class_1_agri')


# --- Custom Dataset Class ---
class CustomBinaryClassDataset(Dataset):
    def __init__(self, non_agri_dir, agri_dir, transform=None):
        self.transform = transform
        self.image_paths = []
        self.labels = []

        for fname in os.listdir(non_agri_dir):
            self.image_paths.append(os.path.join(non_agri_dir, fname))
            self.labels.append(0)

        for fname in os.listdir(agri_dir):
            self.image_paths.append(os.path.join(agri_dir, fname))
            self.labels.append(1)

        indices = np.random.permutation(len(self.image_paths))
        self.image_paths = [self.image_paths[i] for i in indices]
        self.labels = [self.labels[i] for i in indices]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


# --- Data Transformations ---
test_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.ToTensor(), 
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# --- Task 1: Custom Transformation Pipeline ---
custom_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(45),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# Task 2: ImageFolder dataset
imagefolder_dataset = datasets.ImageFolder(
    root=base_dir,
    transform=custom_transform
)

print(f"Total images: {len(imagefolder_dataset)}")
print(f"Classes: {imagefolder_dataset.classes}")
print(f"Class-to-Index mapping: {imagefolder_dataset.class_to_idx}")


def imshow(img):
    img = img / 2 + 0.5  # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))


def main():
    BATCH_SIZE = 8

    custom_dataset = CustomBinaryClassDataset(dir_non_agri, dir_agri, transform=custom_transform)
    custom_loader = DataLoader(custom_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    imagefolder_loader = DataLoader(imagefolder_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    print("DataLoaders created successfully!")

    images_custom, labels_custom = next(iter(custom_loader))
    print(f"Images batch shape (Custom loader): {images_custom.shape}")
    print(f"Labels batch shape (Custom loader): {labels_custom.shape}")

    images_inbuilt, labels_inbuilt = next(iter(imagefolder_loader))
    print(f"Images batch shape (PyTorch in-built loader): {images_inbuilt.shape}")
    print(f"Labels batch shape (PyTorch in-built loader): {labels_inbuilt.shape}")

    plt.figure(figsize=(12, 6))
    for i in range(BATCH_SIZE):
        ax = plt.subplot(2, 4, i + 1)
        imshow(images_inbuilt[i])
        plt.title(f"PyTorch_loader Label:{labels_inbuilt[i].item()}")
        plt.axis("off")    

    plt.figure(figsize=(12, 6))
    for i in range(BATCH_SIZE):
        ax = plt.subplot(2, 4, i + 1)
        imshow(images_custom[i])
        plt.title(f"Custom_loader Label:{labels_custom[i].item()}")
        plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()
