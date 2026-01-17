"""
Synthetic dataset generator for forest monitoring ML models.
Creates realistic drone images with ground truth labels.
"""
import cv2
import numpy as np
import os
import json
import random
from pathlib import Path
from typing import List, Tuple, Dict
import math

class SyntheticForestDatasetGenerator:
    """Generate synthetic forest datasets for training ML models."""
    
    def __init__(self, output_dir: str = "ml_datasets"):
        """Initialize dataset generator."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Dataset directories
        self.yolo_dir = self.output_dir / "yolo_detection"
        self.classification_dir = self.output_dir / "health_classification"
        
        # Create directory structure
        self._