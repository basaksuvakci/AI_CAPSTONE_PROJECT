if __name__ == "__main__":
    import warnings
    warnings.filterwarnings('ignore')
    
    import os
    import random
    import time
    from pathlib import Path
    import tarfile

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torchvision import transforms, datasets
    from torch.utils.data import DataLoader, random_split
    from sklearn.metrics import accuracy_score
    from tqdm import tqdm
    import matplotlib.pyplot as plt

    # -------------------------------
    # GLOBAL SETTINGS
    # -------------------------------
    SEED = 42
    EXTRACT_DIR = "."
    DATASET_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/4Z1fwRR295-1O3PMQBH6Dg/images-dataSAT.tar"
    IMG_SIZE = 64
    BATCH_SIZE = 128
    LR = 0.001
    EPOCHS = 3
    MODEL_NAME = "ai_capstone_pytorch_state_dict.pth"
    NUM_CLASSES = 2
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # -------------------------------
    # REPRODUCIBILITY
    # -------------------------------
    def set_seed(seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def worker_init_fn(worker_id):
        worker_seed = SEED + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    set_seed(SEED)
    print(f"Global seed set to {SEED}, device: {DEVICE}")

    # -------------------------------
    # DATA DOWNLOAD & EXTRACTION
    # -------------------------------
    def download_and_extract_tar(url: str, extract_dir: str):
        tar_path = os.path.join(extract_dir, Path(url).name)
        if not os.path.exists(tar_path):
            import httpx
            print(f"Downloading dataset from {url}...")
            response = httpx.get(url, follow_redirects=True)
            response.raise_for_status()
            with open(tar_path, "wb") as f:
                f.write(response.content)
            print(f"Downloaded to {tar_path}")

        print("Extracting dataset...")
        with tarfile.open(tar_path, "r:*") as tar_ref:
            tar_ref.extractall(path=extract_dir)
        print(f"Extraction completed to {extract_dir}")

    # Attempt SkillsNetwork, fallback if unavailable
    try:
        import skillsnetwork
        skillsnetwork.prepare(url=DATASET_URL, path=EXTRACT_DIR, overwrite=True)
        print("Dataset prepared with SkillsNetwork.")
    except Exception as e:
        print(f"SkillsNetwork preparation failed: {e}")
        download_and_extract_tar(DATASET_URL, EXTRACT_DIR)

    DATASET_PATH = os.path.join(EXTRACT_DIR, "images_dataSAT")
    print(f"Dataset path: {DATASET_PATH}")

    # -------------------------------
    # DATA TRANSFORMS & DATALOADERS
    # -------------------------------
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation(40),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(0, shear=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    full_dataset = datasets.ImageFolder(DATASET_PATH, transform=train_transform)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    val_dataset.dataset.transform = val_transform  # override transforms for validation

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print("Dataloaders ready.")

    # -------------------------------
    # MODEL DEFINITION
    # -------------------------------
    model = nn.Sequential(
        nn.Conv2d(3, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(32),
        nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(64),
        nn.Conv2d(64, 128, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(128),
        nn.Conv2d(128, 256, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(256),
        nn.Conv2d(256, 512, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(512),
        nn.Conv2d(512, 1024, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(1024),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(1024, 2048), nn.ReLU(), nn.BatchNorm1d(2048), nn.Dropout(0.4),
        nn.Linear(2048, NUM_CLASSES)
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    print("Model ready.")

    # -------------------------------
    # TRAINING LOOP
    # -------------------------------
    best_val_loss = float('inf')
    loss_history, acc_history = {'train': [], 'val': []}, {'train': [], 'val': []}

    for epoch in range(EPOCHS):
        start_time = time.time()
        
        # Training
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)

        avg_val_loss = val_loss / len(val_loader)
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_NAME)

        loss_history['train'].append(train_loss / len(train_loader))
        loss_history['val'].append(val_loss / len(val_loader))
        acc_history['train'].append(train_correct / train_total)
        acc_history['val'].append(val_correct / val_total)

        epoch_time = time.time() - start_time
        print(f"Epoch {epoch+1} | Train Loss: {loss_history['train'][-1]:.4f}, Val Loss: {loss_history['val'][-1]:.4f}")
        print(f"            Train Acc: {acc_history['train'][-1]:.4f}, Val Acc: {acc_history['val'][-1]:.4f}")
        print(f"Epoch time: {epoch_time:.2f}s\n")
