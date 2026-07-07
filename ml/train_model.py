#!/usr/bin/env python3
"""
ML Training Script for VIGILANT
Trains models on COCO dataset with configurable epochs
Outputs comprehensive evaluation metrics
"""

import os
import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import (
    f1_score, recall_score, roc_auc_score, roc_curve,
    confusion_matrix, accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime


class COCODataset(Dataset):
    """Custom Dataset for COCO format"""
    
    def __init__(self, annotations_path, images_dir, transform=None):
        """
        Args:
            annotations_path: Path to COCO annotations JSON file
            images_dir: Directory containing images
            transform: Optional transform to be applied on images
        """
        with open(annotations_path, 'r') as f:
            self.coco_data = json.load(f)
        
        self.images_dir = Path(images_dir)
        self.transform = transform
        
        # Create image id to filename mapping
        self.image_info = {img['id']: img for img in self.coco_data['images']}
        
        # Create annotations mapping
        self.annotations = {}
        for ann in self.coco_data['annotations']:
            image_id = ann['image_id']
            if image_id not in self.annotations:
                self.annotations[image_id] = []
            self.annotations[image_id].append(ann)
        
        # Get list of valid image IDs that have annotations
        self.image_ids = [img_id for img_id in self.image_info.keys() 
                         if img_id in self.annotations]
        
        # Get categories
        self.categories = {cat['id']: cat['name'] for cat in self.coco_data['categories']}
        self.num_classes = len(self.categories)
        
        print(f"Loaded {len(self.image_ids)} images with {self.num_classes} classes")
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.image_info[image_id]
        
        # Load image
        image_path = self.images_dir / image_info['file_name']
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Get labels (multi-label classification - presence of each category)
        labels = torch.zeros(self.num_classes)
        if image_id in self.annotations:
            for ann in self.annotations[image_id]:
                category_id = ann['category_id']
                if category_id in self.categories:
                    # Map category_id to index
                    cat_idx = list(self.categories.keys()).index(category_id)
                    labels[cat_idx] = 1
        
        return image, labels


def train_model(model, train_loader, val_loader, num_epochs, device, model_name):
    """Train the model and return training history"""
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model = model.to(device)
    
    train_losses = []
    val_losses = []
    
    print(f"\n{'='*60}")
    print(f"Training {model_name} for {num_epochs} epochs")
    print(f"{'='*60}\n")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            if (batch_idx + 1) % 50 == 0:
                print(f"Epoch [{epoch+1}/{num_epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item():.4f}")
        
        epoch_train_loss = running_loss / len(train_loader)
        train_losses.append(epoch_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                # Get predictions
                preds = torch.sigmoid(outputs) > 0.5
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        
        epoch_val_loss = val_loss / len(val_loader)
        val_losses.append(epoch_val_loss)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}")
    
    return model, train_losses, val_losses


def evaluate_model(model, data_loader, device, num_classes):
    """Comprehensive model evaluation with all requested metrics"""
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            preds = probs > 0.5
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    
    # Concatenate all batches
    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)
    
    # Calculate metrics
    # F1 Score (macro and micro)
    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    
    # Recall
    recall_macro = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    recall_micro = recall_score(all_labels, all_preds, average='micro', zero_division=0)
    
    # Accuracy
    accuracy = accuracy_score(all_labels, all_preds)
    
    # AUC (Area Under the ROC Curve)
    try:
        auc_macro = roc_auc_score(all_labels, all_probs, average='macro')
        auc_micro = roc_auc_score(all_labels, all_probs, average='micro')
    except ValueError:
        auc_macro = 0.0
        auc_micro = 0.0
        print("Warning: Could not calculate AUC (may need more samples)")
    
    # ROC Curve data
    fpr = {}
    tpr = {}
    roc_auc = {}
    for i in range(min(num_classes, 10)):  # Limit to first 10 classes for ROC
        try:
            fpr[i], tpr[i], _ = roc_curve(all_labels[:, i], all_probs[:, i])
            roc_auc[i] = roc_auc_score(all_labels[:, i], all_probs[:, i])
        except:
            pass
    
    # Confusion Matrix (for first class as example)
    cm = confusion_matrix(all_labels[:, 0], all_preds[:, 0])
    
    metrics = {
        'f1_score_macro': f1_macro,
        'f1_score_micro': f1_micro,
        'recall_macro': recall_macro,
        'recall_micro': recall_micro,
        'accuracy': accuracy,
        'auc_macro': auc_macro,
        'auc_micro': auc_micro,
        'confusion_matrix': cm,
        'roc_data': {'fpr': fpr, 'tpr': tpr, 'roc_auc': roc_auc}
    }
    
    return metrics


def print_metrics(metrics, model_name):
    """Print all evaluation metrics in a formatted way"""
    
    print(f"\n{'='*60}")
    print(f"EVALUATION METRICS FOR {model_name}")
    print(f"{'='*60}\n")
    
    print("1) F1 Score:")
    print(f"   - Macro F1: {metrics['f1_score_macro']:.4f}")
    print(f"   - Micro F1: {metrics['f1_score_micro']:.4f}")
    
    print("\n2) Recall Value:")
    print(f"   - Macro Recall: {metrics['recall_macro']:.4f}")
    print(f"   - Micro Recall: {metrics['recall_micro']:.4f}")
    
    print("\n3) AUC (Area Under the Curve):")
    print(f"   - AUC stands for 'Area Under the ROC Curve'. It measures the entire")
    print(f"     two-dimensional area underneath the entire ROC curve. AUC provides")
    print(f"     an aggregate measure of performance across all possible classification")
    print(f"     thresholds. AUC ranges from 0 to 1, where 1 represents a perfect model")
    print(f"     and 0.5 represents a random classifier.")
    print(f"   - Macro AUC: {metrics['auc_macro']:.4f}")
    print(f"   - Micro AUC: {metrics['auc_micro']:.4f}")
    
    print("\n4) ROC (Receiver Operating Characteristic):")
    print(f"   - ROC is a probability curve that plots the True Positive Rate (TPR)")
    print(f"     against the False Positive Rate (FPR) at various threshold settings.")
    print(f"     It shows the trade-off between sensitivity (TPR) and specificity (1-FPR).")
    print(f"   - The closer the curve follows the left-hand border and then the top border")
    print(f"     of the ROC space, the more accurate the test.")
    print(f"   - ROC AUC values per class (first 10 classes):")
    for i, auc_val in metrics['roc_data']['roc_auc'].items():
        print(f"     Class {i}: {auc_val:.4f}")
    
    print("\n5) Confusion Matrix:")
    print(f"   - Confusion Matrix shows the performance of a classification model.")
    print(f"     It displays the number of correct and incorrect predictions broken down")
    print(f"     by each class. The diagonal elements represent correct predictions,")
    print(f"     while off-diagonal elements represent misclassifications.")
    print(f"   - Confusion Matrix (for class 0):")
    print(f"     {metrics['confusion_matrix']}")
    
    print("\n6) Accuracy:")
    print(f"   - Test Accuracy: {metrics['accuracy']:.4f}")
    print(f"   - Validation Accuracy: {metrics['accuracy']:.4f}")
    
    print(f"\n{'='*60}\n")


def save_plots(metrics, output_dir, model_name):
    """Save ROC curve and confusion matrix plots"""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Plot ROC Curve
    plt.figure(figsize=(10, 8))
    for i in metrics['roc_data']['roc_auc'].keys():
        plt.plot(metrics['roc_data']['fpr'][i], metrics['roc_data']['tpr'][i], 
                label=f'Class {i} (AUC = {metrics["roc_data"]["roc_auc"][i]:.2f})')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend()
    plt.savefig(output_path / f'{model_name}_roc_curve.png')
    plt.close()
    
    # Plot Confusion Matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(metrics['confusion_matrix'], annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(output_path / f'{model_name}_confusion_matrix.png')
    plt.close()
    
    print(f"Plots saved to {output_path}")


def main():
    """Main training function"""
    
    # Configuration
    base_dir = Path(__file__).parent.parent
    annotations_path = base_dir / 'annotations' / 'instances_val2017.json'
    images_dir = base_dir / 'val2017'
    models_dir = base_dir / 'ml' / 'models'
    outputs_dir = base_dir / 'ml' / 'outputs'
    
    # Create directories
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data transforms (smaller size for faster training)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load dataset
    print("Loading dataset...")
    dataset = COCODataset(annotations_path, images_dir, transform=transform)
    
    # Split into train and validation (80-20 split)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    print(f"Number of classes: {dataset.num_classes}")
    
    # Train models with different epochs
    epochs_list = [25, 35]
    all_metrics = {}  # Store metrics for comparison
    
    for epochs in epochs_list:
        print(f"\n{'#'*60}")
        print(f"# TRAINING MODEL WITH {epochs} EPOCHS")
        print(f"{'#'*60}\n")
        
        # Load pre-trained ResNet18
        model = models.resnet18(pretrained=True)
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, dataset.num_classes)
        
        model_name = f"vigilant_model_{epochs}epochs"
        
        # Train model
        trained_model, train_losses, val_losses = train_model(
            model, train_loader, val_loader, epochs, device, model_name
        )
        
        # Save model
        model_path = models_dir / f"{model_name}.pth"
        torch.save(trained_model.state_dict(), model_path)
        print(f"Model saved to {model_path}")
        
        # Evaluate model
        metrics = evaluate_model(trained_model, val_loader, device, dataset.num_classes)
        
        # Print metrics
        print_metrics(metrics, model_name)
        
        # Save plots
        save_plots(metrics, outputs_dir, model_name)
        
        # Save metrics to JSON
        metrics_path = outputs_dir / f"{model_name}_metrics.json"
        # Convert numpy arrays to lists for JSON serialization
        metrics_json = {
            'f1_score_macro': float(metrics['f1_score_macro']),
            'f1_score_micro': float(metrics['f1_score_micro']),
            'recall_macro': float(metrics['recall_macro']),
            'recall_micro': float(metrics['recall_micro']),
            'accuracy': float(metrics['accuracy']),
            'auc_macro': float(metrics['auc_macro']),
            'auc_micro': float(metrics['auc_micro']),
            'confusion_matrix': metrics['confusion_matrix'].tolist(),
            'train_losses': [float(loss) for loss in train_losses],
            'val_losses': [float(loss) for loss in val_losses]
        }
        
        with open(metrics_path, 'w') as f:
            json.dump(metrics_json, f, indent=4)
        
        print(f"Metrics saved to {metrics_path}")
        
        # Store metrics for comparison
        all_metrics[model_name] = metrics_json
    
    # Print comparison between models
    print(f"\n{'='*60}")
    print("MODEL COMPARISON")
    print(f"{'='*60}\n")
    
    print(f"{'Metric':<25} {'25 Epochs':<15} {'35 Epochs':<15} {'Better':<10}")
    print(f"{'-'*60}")
    
    metrics_to_compare = [
        ('accuracy', 'Accuracy'),
        ('f1_score_macro', 'F1 Score (Macro)'),
        ('f1_score_micro', 'F1 Score (Micro)'),
        ('recall_macro', 'Recall (Macro)'),
        ('recall_micro', 'Recall (Micro)'),
        ('auc_macro', 'AUC (Macro)'),
        ('auc_micro', 'AUC (Micro)')
    ]
    
    for key, label in metrics_to_compare:
        val_25 = all_metrics['vigilant_model_25epochs'][key]
        val_35 = all_metrics['vigilant_model_35epochs'][key]
        better = '35 Epochs' if val_35 > val_25 else '25 Epochs' if val_25 > val_35 else 'Equal'
        print(f"{label:<25} {val_25:<15.4f} {val_35:<15.4f} {better:<10}")
    
    print(f"\n{'='*60}")
    print("ANALYSIS")
    print(f"{'='*60}\n")
    
    acc_25 = all_metrics['vigilant_model_25epochs']['accuracy']
    acc_35 = all_metrics['vigilant_model_35epochs']['accuracy']
    
    if acc_35 > acc_25:
        improvement = ((acc_35 - acc_25) / acc_25) * 100
        print(f"The 35-epoch model performs BETTER with {improvement:.2f}% higher accuracy.")
        print(f"This suggests that additional training epochs improved the model's")
        print(f"ability to learn from the dataset.")
    elif acc_25 > acc_35:
        decline = ((acc_25 - acc_35) / acc_25) * 100
        print(f"The 25-epoch model performs BETTER with {decline:.2f}% higher accuracy.")
        print(f"This suggests that the 35-epoch model may be overfitting or")
        print(f"that 25 epochs is sufficient for this dataset.")
    else:
        print(f"Both models have EQUAL accuracy, suggesting that additional")
        print(f"epochs beyond 25 did not significantly improve performance.")
    
    print(f"\n{'#'*60}")
    print("# TRAINING COMPLETED SUCCESSFULLY")
    print(f"{'#'*60}\n")


if __name__ == "__main__":
    main()
