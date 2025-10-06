# AI CAPSTONE PROJECT 5_editted
# Land Classification: CNN-Transformer Integration Evaluation



import os
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms, datasets

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_curve, roc_auc_score, log_loss,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

print("Imported PyTorch libraries")

# ============================================================
# Safe Download Utility
# ============================================================
def safe_download(url, path):
    """Try to download a file with requests, otherwise rely on manual download."""
    if os.path.exists(path):
        print(f"✔ File already exists: {path}")
        return
    try:
        print(f"⬇ Downloading from {url} ...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"✔ Successfully downloaded: {path}")
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print(f"➡ Please download manually and place it here:\n   {path}")


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# CNN + ViT Hybrid Model (same as training script)
# ============================================================
class ConvNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(64),
            nn.Conv2d(64, 128, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(128),
            nn.Conv2d(128, 256, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(256),
            nn.Conv2d(256, 512, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(512),
            nn.Conv2d(512, 1024, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2), nn.BatchNorm2d(1024),
        )

    def forward_features(self, x):
        return self.features(x)  # (B,1024,H,W)


class PatchEmbed(nn.Module):
    def __init__(self, input_channel=1024, embed_dim=768):
        super().__init__()
        self.proj = nn.Conv2d(input_channel, embed_dim, kernel_size=1)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)  # (B,L,D)
        return x


class MHSA(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(B, N, self.heads, -1).transpose(1, 2)
        k = k.reshape(B, N, self.heads, -1).transpose(1, 2)
        v = v.reshape(B, N, self.heads, -1).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = torch.matmul(attn, v).transpose(1, 2).reshape(B, N, D)
        return self.proj_drop(self.proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4., dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = MHSA(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(), nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):
    def __init__(self, in_ch=1024, num_classes=2,
                 embed_dim=768, depth=6, heads=8,
                 mlp_ratio=4., dropout=0.1, max_tokens=50):
        super().__init__()
        self.patch = PatchEmbed(in_ch, embed_dim)
        self.cls   = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos   = nn.Parameter(torch.randn(1, max_tokens, embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch(x)
        B, L, _ = x.shape
        cls = self.cls.expand(B, -1, -1)
        x = torch.cat((cls, x), 1)
        x = x + self.pos[:, :L+1]
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x)[:, 0])


class CNN_ViT_Hybrid(nn.Module):
    def __init__(self, num_classes=2, embed_dim=768, depth=6, heads=8):
        super().__init__()
        self.cnn = ConvNet(num_classes)
        self.vit = ViT(num_classes=num_classes, embed_dim=embed_dim, depth=depth, heads=heads)

    def forward(self, x):
        return self.vit(self.cnn.forward_features(x))


# ============================================================
# Main Evaluation Function
# ============================================================
def main():
    data_dir = "."

    # ----------------------------
    # Download model weights
    # ----------------------------
    pytorch_state_dict_url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/rFBrDlu1NNcAzir5Uww8eg/pytorch-cnn-vit-ai-capstone-model-state-dict.pth"
    pytorch_state_dict_name = "pytorch_cnn_vit_ai_capstone_model_state_dict.pth"
    pytorch_state_dict_path = os.path.join(data_dir, pytorch_state_dict_name)

    safe_download(pytorch_state_dict_url, pytorch_state_dict_path)

    # ----------------------------
    # Seed for reproducibility
    # ----------------------------
    SEED = 7331
    set_seed(SEED)
    print(f"Global seed set to {SEED} - deterministic mode")

    # ----------------------------
    # Dataset setup
    # ----------------------------
    dataset_path = os.path.join(data_dir, "images_dataSAT")
    img_w, img_h = 64, 64
    batch_size = 128
    num_classes = 2
    agri_class_labels = ["non-agri", "agri"]

    transform = transforms.Compose([
        transforms.Resize((img_w, img_h)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(dataset_path, transform=transform)
    test_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # ----------------------------
    # Model setup
    # ----------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNN_ViT_Hybrid(num_classes=num_classes).to(device)

    if os.path.exists(pytorch_state_dict_path):
        model.load_state_dict(torch.load(pytorch_state_dict_path, map_location=device), strict=False)
        print("✔ Model weights loaded successfully.")
    else:
        raise FileNotFoundError(
            f"❌ Model file not found at {pytorch_state_dict_path}.\n"
            f"➡ Please download it manually and place it in the script folder."
        )

    # ----------------------------
    # Evaluation
    # ----------------------------
    all_preds, all_labels, all_probs = [], [], []
    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            probs = F.softmax(outputs, dim=1)[:, 1]
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    # ----------------------------
    # Metrics
    # ----------------------------
    def print_metrics(y_true, y_pred, y_prob, class_labels, model_name):
        metrics = {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred),
            "Recall": recall_score(y_true, y_pred),
            "F1 Score": f1_score(y_true, y_pred),
            "ROC-AUC": roc_auc_score(y_true, y_prob),
            "Loss": log_loss(y_true, y_prob),
        }
        print(f"\nEvaluation for {model_name}")
        for k, v in metrics.items():
            print(f"{k:10}: {v:.4f}")
        print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=class_labels))

        disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix(y_true, y_pred),
                                      display_labels=class_labels)
        disp.plot()
        plt.show()

    print_metrics(all_labels, all_preds, np.array(all_probs), agri_class_labels, "PyTorch CNN-ViT Hybrid")

    # ----------------------------
    # ROC Curve
    # ----------------------------
    def plot_roc(y_true, y_prob, model_name):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.4f})')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()

    plot_roc(np.array(all_labels), np.array(all_probs), "PyTorch Model")
    plt.show()


if __name__ == "__main__":
    main()

