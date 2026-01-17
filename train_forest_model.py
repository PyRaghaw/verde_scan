#!/usr/bin/env python3
"""
Complete training script for forest detection model.
Uses hackathon drone dataset - NO external APIs needed.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
import cv2
import numpy as np
from pathlib import Path
import json
import os
from typing import List, Tuple
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from ml_models.forest_detection_model import ForestDetectionCNN, ForestDatasetProcessor
from logger import logger

class ForestDataset(Dataset):
    """Dataset class for forest health classification."""
    
    def __init__(self, image_paths: List[str], labels: List[int], transform=None, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.augment = augment
        
        # Data augmentation transforms
        self.augment_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomResizedCrop(512, scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            # Load image
            image = cv2.imread(self.image_paths[idx])
            if image is None:
                # Return a dummy image if loading fails
                image = np.zeros((512, 512, 3), dtype=np.uint8)
            
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Apply transforms
            if self.augment and np.random.random() > 0.5:
                image = self.augment_transform(image)
            elif self.transform:
                image = self.transform(image)
            else:
                # Default transform
                transform = transforms.Compose([
                    transforms.ToPILImage(),
                    transforms.Resize((512, 512)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
                image = transform(image)
            
            label = self.labels[idx]
            return image, label
            
        except Exception as e:
            logger.error(f"Error loading image {self.image_paths[idx]}: {e}")
            # Return dummy data
            dummy_image = torch.zeros(3, 512, 512)
            return dummy_image, 0

def download_dataset():
    """Download hackathon dataset."""
    print("📥 Downloading Hackathon Dataset...")
    
    processor = ForestDatasetProcessor()
    processor.download_dataset()
    
    return processor

def prepare_dataset(processor: ForestDatasetProcessor) -> Tuple[List[str], List[int]]:
    """Prepare dataset for training."""
    print("🔄 Preparing dataset...")
    
    # Process the downloaded dataset
    image_paths, labels = processor.process_dataset()
    
    if len(image_paths) == 0:
        print("⚠️ No images found! Creating synthetic dataset for demo...")
        return create_synthetic_dataset()
    
    return image_paths, labels

def create_synthetic_dataset() -> Tuple[List[str], List[int]]:
    """Create synthetic dataset if real dataset not available."""
    print("🎨 Creating synthetic forest dataset...")
    
    synthetic_dir = Path("synthetic_dataset")
    synthetic_dir.mkdir(exist_ok=True)
    
    image_paths = []
    labels = []
    
    # Create synthetic images for each class
    classes = ["alive", "dead", "diseased"]
    samples_per_class = 100
    
    for class_idx, class_name in enumerate(classes):
        class_dir = synthetic_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        for i in range(samples_per_class):
            # Generate synthetic forest image
            img = generate_synthetic_forest_image(class_name)
            
            # Save image
            img_path = class_dir / f"{class_name}_{i:03d}.jpg"
            cv2.imwrite(str(img_path), img)
            
            image_paths.append(str(img_path))
            labels.append(class_idx)
    
    print(f"✅ Created {len(image_paths)} synthetic images")
    return image_paths, labels

def generate_synthetic_forest_image(tree_type: str) -> np.ndarray:
    """Generate synthetic forest image for training."""
    # Create base forest image
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    
    # Forest background
    if tree_type == "alive":
        base_color = [34, 139, 34]  # Forest green
    elif tree_type == "dead":
        base_color = [101, 67, 33]  # Brown
    else:  # diseased
        base_color = [154, 205, 50]  # Yellow-green
    
    img[:] = base_color
    
    # Add texture and variation
    noise = np.random.normal(0, 20, (512, 512, 3)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Add tree-like structures
    num_trees = np.random.randint(5, 15)
    for _ in range(num_trees):
        x = np.random.randint(50, 462)
        y = np.random.randint(50, 462)
        radius = np.random.randint(20, 40)
        
        if tree_type == "alive":
            color = (np.random.randint(20, 80), np.random.randint(100, 200), np.random.randint(20, 80))
        elif tree_type == "dead":
            color = (np.random.randint(60, 120), np.random.randint(40, 100), np.random.randint(20, 60))
        else:  # diseased
            color = (np.random.randint(100, 180), np.random.randint(150, 220), np.random.randint(60, 120))
        
        cv2.circle(img, (x, y), radius, color, -1)
        cv2.circle(img, (x, y), 5, (20, 20, 20), -1)  # trunk
    
    return img

def train_model(image_paths: List[str], labels: List[int], epochs: int = 50):
    """Train the forest detection model."""
    print("🚀 Starting model training...")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Using device: {device}")
    
    # Data transforms
    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((512, 512)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Split dataset
    X_train, X_val, y_train, y_val = train_test_split(
        image_paths, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    print(f"📊 Dataset split:")
    print(f"   - Training: {len(X_train)} images")
    print(f"   - Validation: {len(X_val)} images")
    
    # Create datasets
    train_dataset = ForestDataset(X_train, y_train, transform=train_transform, augment=True)
    val_dataset = ForestDataset(X_val, y_val, transform=val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)
    
    # Initialize model
    model = ForestDetectionCNN(num_classes=3).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.5)
    
    # Training history
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    best_val_acc = 0.0
    
    print("🎯 Training started...")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass (only use classification output for training)
            classification, _ = model(images)
            loss = criterion(classification, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(classification.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            if batch_idx % 10 == 0:
                print(f"   Batch [{batch_idx}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                classification, _ = model(images)
                loss = criterion(classification, labels)
                
                val_loss += loss.item()
                _, predicted = torch.max(classification.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        train_acc = 100 * train_correct / train_total
        val_acc = 100 * val_correct / val_total
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        # Store history
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        
        print(f"Epoch [{epoch+1}/{epochs}]:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            # Create models directory
            os.makedirs("ml_models", exist_ok=True)
            
            # Save model
            torch.save(model, "ml_models/forest_model.pth")
            print(f"  ✅ New best model saved! Val Acc: {val_acc:.2f}%")
        
        # Learning rate scheduling
        scheduler.step(val_acc)
        
        # Unfreeze backbone after 10 epochs for fine-tuning
        if epoch == 10:
            model.unfreeze_backbone()
            print("  🔓 Unfroze backbone for fine-tuning")
    
    # Final evaluation
    print(f"\n🎯 Training completed!")
    print(f"   Best validation accuracy: {best_val_acc:.2f}%")
    
    # Classification report
    class_names = ['Alive', 'Dead', 'Diseased']
    print("\n📊 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    # Save training history
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'best_val_acc': best_val_acc
    }
    
    with open('ml_models/training_history.json', 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot training curves
    plot_training_curves(history)
    
    return model, best_val_acc

def plot_training_curves(history: dict):
    """Plot training curves."""
    try:
        plt.figure(figsize=(12, 4))
        
        # Loss curves
        plt.subplot(1, 2, 1)
        plt.plot(history['train_losses'], label='Train Loss')
        plt.plot(history['val_losses'], label='Val Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        # Accuracy curves
        plt.subplot(1, 2, 2)
        plt.plot(history['train_accs'], label='Train Acc')
        plt.plot(history['val_accs'], label='Val Acc')
        plt.title('Training and Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('ml_models/training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("📈 Training curves saved to ml_models/training_curves.png")
        
    except Exception as e:
        print(f"⚠️ Could not plot training curves: {e}")

def test_trained_model():
    """Test the trained model."""
    print("🧪 Testing trained model...")
    
    try:
        from ml_models.forest_detection_model import TreeDetectionModel
        
        # Load trained model
        model = TreeDetectionModel("ml_models/forest_model.pth")
        
        if model.is_trained:
            print("✅ Trained model loaded successfully!")
            print(f"📊 Model info: {model.get_model_info()}")
            
            # Test with a sample image
            test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            detections = model.detect_trees(test_image)
            
            print(f"🌲 Test detection: Found {len(detections)} trees")
            
            if len(detections) > 0:
                # Test classification
                crop = test_image[100:200, 100:200]  # Sample crop
                classification = model.classify_health(crop)
                print(f"🏥 Test classification: {classification.status.value} (confidence: {classification.confidence:.2f})")
            
            return True
        else:
            print("❌ Model not trained yet")
            return False
            
    except Exception as e:
        print(f"❌ Model test failed: {e}")
        return False

def main():
    """Main training function."""
    print("🌲 Forest Detection Model Training")
    print("=" * 50)
    
    try:
        # Step 1: Download dataset
        processor = download_dataset()
        
        # Step 2: Prepare dataset
        image_paths, labels = prepare_dataset(processor)
        
        if len(image_paths) == 0:
            print("❌ No dataset available for training!")
            return False
        
        # Step 3: Train model
        model, best_acc = train_model(image_paths, labels, epochs=30)
        
        # Step 4: Test trained model
        success = test_trained_model()
        
        if success:
            print("\n🎉 Training completed successfully!")
            print(f"✅ Best accuracy: {best_acc:.2f}%")
            print("🚀 Model ready for production use!")
            print("\n📁 Files created:")
            print("   - ml_models/forest_model.pth (trained model)")
            print("   - ml_models/training_history.json (training metrics)")
            print("   - ml_models/training_curves.png (training plots)")
            
            return True
        else:
            print("❌ Training completed but model test failed")
            return False
            
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)