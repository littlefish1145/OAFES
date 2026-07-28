"""
ModelNet40 point cloud dataset loader for OAFES 3D.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple


class ModelNet40Dataset(Dataset):
    """
    ModelNet40 dataset for point cloud classification.
    
    Downloads and loads ModelNet40 dataset, returns point clouds with labels.
    """
    
    # ModelNet40 class names
    CLASSES = [
        'airplane', 'bathtub', 'bed', 'bench', 'bookshelf', 'bottle', 'bowl', 'car',
        'chair', 'cone', 'cup', 'curtain', 'desk', 'door', 'dresser', 'flower_pot',
        'glass_box', 'guitar', 'keyboard', 'lamp', 'laptop', 'mantel', 'monitor',
        'night_stand', 'person', 'piano', 'plant', 'radio', 'range_hood', 'sink',
        'sofa', 'stairs', 'stool', 'table', 'tent', 'toilet', 'tv_stand', 'vase',
        'wardrobe', 'xbox'
    ]
    
    def __init__(
        self,
        root: str = "./data/modelnet40",
        train: bool = True,
        num_points: int = 1024,
        normalize: bool = True,
    ):
        """
        Args:
            root: Dataset root directory
            train: Whether to use training split
            num_points: Number of points per sample
            normalize: Whether to normalize point clouds
        """
        self.root = root
        self.train = train
        self.num_points = num_points
        self.normalize = normalize
        
        self.data = []
        self.labels = []
        
        self._load_data()

    def _load_data(self):
        """Load ModelNet40 data."""
        split = "train" if self.train else "test"
        
        for label_idx, class_name in enumerate(self.CLASSES):
            dir_path = os.path.join(self.root, class_name, split)
            if not os.path.exists(dir_path):
                continue
                
            for filename in os.listdir(dir_path):
                if filename.endswith('.off'):
                    filepath = os.path.join(dir_path, filename)
                    points = self._load_off(filepath)
                    if points is not None:
                        self.data.append(points)
                        self.labels.append(label_idx)
        
        print(f"Loaded {len(self.data)} samples from ModelNet40 ({split})")

    def _load_off(self, filepath: str) -> Optional[np.ndarray]:
        """
        Load OFF file and extract point cloud.
        
        Args:
            filepath: Path to OFF file
            
        Returns:
            Point cloud array [N, 3] or None if failed
        """
        try:
            with open(filepath, 'r') as f:
                # Skip header
                header = f.readline().strip()
                if header == 'OFF':
                    line = f.readline().strip()
                else:
                    line = header[3:].strip()
                
                parts = line.split()
                num_vertices = int(parts[0])
                num_faces = int(parts[1])
                
                # Read vertices
                vertices = []
                for _ in range(num_vertices):
                    parts = f.readline().strip().split()
                    if len(parts) >= 3:
                        vertices.append([float(parts[0]), float(parts[1]), float(parts[2])])
                
                return np.array(vertices, dtype=np.float32)
        except Exception as e:
            return None

    def _sample_points(self, points: np.ndarray) -> np.ndarray:
        """
        Sample or pad points to target number.
        
        Args:
            points: Input point cloud [N, 3]
            
        Returns:
            Sampled point cloud [num_points, 3]
        """
        n = len(points)
        
        if n >= self.num_points:
            indices = np.random.choice(n, self.num_points, replace=False)
            return points[indices]
        else:
            # Pad with random sampling
            indices = np.random.choice(n, self.num_points, replace=True)
            return points[indices]

    def _normalize_points(self, points: np.ndarray) -> np.ndarray:
        """
        Normalize point cloud to unit sphere.
        
        Args:
            points: Point cloud [N, 3]
            
        Returns:
            Normalized point cloud
        """
        centroid = np.mean(points, axis=0)
        points = points - centroid
        distances = np.linalg.norm(points, axis=1)
        max_dist = np.max(distances)
        if max_dist > 1e-8:
            points = points / max_dist
        return points

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        points = self.data[idx]
        label = self.labels[idx]
        
        # Sample points
        points = self._sample_points(points)
        
        # Normalize
        if self.normalize:
            points = self._normalize_points(points)
        
        return (
            torch.from_numpy(points),  # [N, 3]
            torch.tensor(label, dtype=torch.long),
        )


class SimpleModelNet40Dataset(Dataset):
    """
    Simple synthetic point cloud dataset for testing.
    Generates random point clouds with different shapes for each class.
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        num_samples_per_class: int = 500,
        num_points: int = 1024,
        noise_level: float = 0.05,
    ):
        """
        Args:
            num_classes: Number of classes
            num_samples_per_class: Samples per class
            num_points: Points per sample
            noise_level: Noise level for point clouds
        """
        self.num_classes = num_classes
        self.num_samples_per_class = num_samples_per_class
        self.num_points = num_points
        self.noise_level = noise_level
        
        self.data = []
        self.labels = []
        
        self._generate_data()
    
    def _generate_data(self):
        """Generate synthetic point clouds."""
        np.random.seed(42)
        
        for class_idx in range(self.num_classes):
            for _ in range(self.num_samples_per_class):
                points = self._generate_shape(class_idx)
                self.data.append(points)
                self.labels.append(class_idx)
    
    def _generate_shape(self, class_idx: int) -> np.ndarray:
        """
        Generate a synthetic shape for a given class.
        
        Different classes get different base shapes.
        """
        n = self.num_points
        
        # Use class_idx to generate different shapes
        seed = class_idx * 1000
        
        if class_idx % 4 == 0:
            # Sphere
            phi = np.random.uniform(0, np.pi, n)
            theta = np.random.uniform(0, 2 * np.pi, n)
            r = 0.5 + 0.1 * np.sin(class_idx)
            x = r * np.sin(phi) * np.cos(theta)
            y = r * np.sin(phi) * np.sin(theta)
            z = r * np.cos(phi)
        elif class_idx % 4 == 1:
            # Box
            x = np.random.uniform(-0.5, 0.5, n) * (1 + 0.2 * np.sin(class_idx))
            y = np.random.uniform(-0.5, 0.5, n) * (1 + 0.2 * np.cos(class_idx))
            z = np.random.uniform(-0.5, 0.5, n) * (1 + 0.2 * np.sin(class_idx * 2))
        elif class_idx % 4 == 2:
            # Cylinder
            theta = np.random.uniform(0, 2 * np.pi, n)
            z = np.random.uniform(-0.5, 0.5, n)
            r = 0.4 + 0.1 * np.cos(class_idx)
            x = r * np.cos(theta)
            y = r * np.sin(theta)
        else:
            # Cone
            theta = np.random.uniform(0, 2 * np.pi, n)
            z = np.random.uniform(0, 1, n) - 0.5
            r = (1 - z + 0.5) * 0.4 * (1 + 0.1 * np.sin(class_idx))
            x = r * np.cos(theta)
            y = r * np.sin(theta)
        
        # Add noise
        noise = np.random.randn(n, 3) * self.noise_level
        points = np.stack([x, y, z], axis=1) + noise
        
        return points.astype(np.float32)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        points = self.data[idx]
        label = self.labels[idx]
        
        return (
            torch.from_numpy(points),
            torch.tensor(label, dtype=torch.long),
        )


def get_modelnet40_dataloaders(
    root: str = "./data/modelnet40",
    batch_size: int = 16,
    num_points: int = 1024,
    num_workers: int = 0,
):
    """
    Create ModelNet40 dataloaders.
    
    Args:
        root: Dataset root
        batch_size: Batch size
        num_points: Number of points per sample
        num_workers: Number of data loading workers
        
    Returns:
        (train_loader, test_loader)
    """
    train_dataset = ModelNet40Dataset(
        root=root,
        train=True,
        num_points=num_points,
    )
    
    test_dataset = ModelNet40Dataset(
        root=root,
        train=False,
        num_points=num_points,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, test_loader


def get_synthetic_dataloaders(
    num_classes: int = 10,
    batch_size: int = 32,
    num_points: int = 1024,
    num_workers: int = 0,
):
    """
    Create synthetic point cloud dataloaders for testing.
    
    Args:
        num_classes: Number of classes
        batch_size: Batch size
        num_points: Number of points per sample
        num_workers: Number of workers
        
    Returns:
        (train_loader, test_loader)
    """
    train_dataset = SimpleModelNet40Dataset(
        num_classes=num_classes,
        num_samples_per_class=400,
        num_points=num_points,
    )
    
    test_dataset = SimpleModelNet40Dataset(
        num_classes=num_classes,
        num_samples_per_class=100,
        num_points=num_points,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    return train_loader, test_loader
