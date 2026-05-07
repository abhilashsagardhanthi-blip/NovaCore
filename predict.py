import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import csv

# ============================================================================
# CONFIGURATION
# ============================================================================

MODEL_PATH = Path("best_model.pth")
TEST_DIR = Path("data/test")
OUTPUT_PATH = Path("submission.csv")
SAMPLE_SUBMISSION_PATH = Path("sample_submission.csv")

# MUST MATCH YOUR UPDATED TRAIN.PY
NUM_CLASSES = 3 
BATCH_SIZE = 32  
IMAGE_SIZE = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ============================================================================
# MODEL (Updated to match your optimized train.py)
# ============================================================================

class ResNet18Classifier(nn.Module):
    def __init__(self, num_classes=3):
        super(ResNet18Classifier, self).__init__()
        self.resnet = models.resnet18(weights=None)
        resnet_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        
        # This architecture must match exactly what you used in train.py
        self.classifier = nn.Sequential(
            nn.Linear(resnet_features, 512),
            nn.BatchNorm1d(512), 
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.resnet(x)
        return self.classifier(features)


# ============================================================================
# DATASET & TRANSFORMS
# ============================================================================

class TestDataset(Dataset):
    def __init__(self, image_dir: Path, transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.images = []
        if self.image_dir.exists():
            seen = set()
            for ext in ["*.jpg", "*.jpeg", "*.png"]:
                for img in self.image_dir.glob(ext):
                    key = img.name.lower()
                    if key not in seen:
                        seen.add(key)
                        self.images.append(img)
        self.images.sort(key=lambda x: x.name)
        print(f"   Found {len(self.images)} images in {image_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as e:
            image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (128, 128, 128))
        if self.transform:
            image = self.transform(image)
        return image, img_path.stem

test_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ============================================================================
# INFERENCE LOGIC
# ============================================================================

def predict_on_dataset(model, dataloader, device):
    predictions = []
    model.eval()
    with torch.no_grad():
        for images, filenames in tqdm(dataloader, desc="Predicting with TTA"):
            images = images.to(device)
            
            # Predict on original
            outputs1 = model(images)
            
            # Predict on flipped version
            outputs2 = model(torch.flip(images, dims=[3]))
            
            # Average the results (only for the first 2 classes)
            avg_outputs = (outputs1[:, :2] + outputs2[:, :2]) / 2
            
            probs = torch.nn.functional.softmax(avg_outputs, dim=1)
            confidences, predicted = probs.max(1)
            
            for fid, pred, conf in zip(filenames, predicted.cpu().numpy(), confidences.cpu().numpy()):
                predictions.append({
                    "image_id": fid,
                    "prediction": int(pred),
                    "confidence": float(conf),
                })
    return predictions

def load_expected_image_ids():
    if not SAMPLE_SUBMISSION_PATH.exists():
        return None
    with open(SAMPLE_SUBMISSION_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [row["image_id"] for row in reader]

def main():
    print("=" * 60)
    print("   Chihuahua vs Muffin - Prediction")
    print("=" * 60)

    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        return 1

    print("\n[1/4] Loading model...")
    model = ResNet18Classifier(num_classes=NUM_CLASSES)
    try:
        state = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state)
        model = model.to(device)
        model.eval()
        print(f"   [OK] Loaded {MODEL_PATH}")
    except Exception as e:
        print(f"[ERROR] Model loading failed: {e}")
        return 1

    print("\n[2/4] Predicting on test images...")
    test_dataset = TestDataset(TEST_DIR, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    predictions = predict_on_dataset(model, test_loader, device)
    pred_by_id = {p["image_id"]: p for p in predictions}

    print("\n[3/4] Aligning to submission format...")
    expected_ids = load_expected_image_ids()
    if expected_ids is not None:
        rows = []
        for image_id in expected_ids:
            if image_id in pred_by_id:
                rows.append(pred_by_id[image_id])
            else:
                rows.append({"image_id": image_id, "prediction": 0, "confidence": 0.5})
        predictions = rows

    print("\n[4/4] Writing submission.csv...")
    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "prediction", "confidence"])
        writer.writeheader()
        writer.writerows(predictions)
    
    print("\n" + "=" * 60)
    print("   Submission ready for Kaggle upload")
    print("=" * 60)
    return 0

if __name__ == "__main__":
    exit(main())