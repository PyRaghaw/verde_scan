"""
Complete forest monitoring ML processor implementation.
"""
import cv2
import numpy as np
import os
import time
from datetime import datetime
from typing import List, Optional

from models.ml_processor import MLProcessor, GeminiIntegration
from models.data_structures import (
    TreeDetection, HealthClassification, TreeResult, 
    ProcessingResult, ImageMetadata
)
from core.cv_processor import CVTreeDetector, ImageProcessor
from core.health_classifier import TreeHealthClassifier
# Use trained ML model instead of CV-based processing
from ml_models.forest_detection_model import TreeDetectionModel
from config import settings
from logger import logger

class ForestMLProcessor(MLProcessor):
    """Complete ML processor for forest monitoring system using trained models."""
    
    def __init__(self):
        """Initialize the forest ML processor with trained model."""
        # Use trained ML model instead of CV-based detection
        self.ml_model = TreeDetectionModel("ml_models/forest_model.pth")
        
        # Fallback to CV if trained model not available
        if not self.ml_model.is_trained:
            logger.warning("⚠️ Trained model not found, using CV fallback")
            self.tree_detector = CVTreeDetector(
                confidence_threshold=settings.detection_confidence_threshold
            )
            self.health_classifier = TreeHealthClassifier(None)
        
        self.image_processor = ImageProcessor()
        self._is_loaded = True
        
        logger.info("ForestMLProcessor initialized with trained ML model")
    
    def detect_trees(self, image: np.ndarray) -> List[TreeDetection]:
        """
        Detect individual trees in the drone image using trained ML model.
        
        Args:
            image: Input drone image as numpy array
            
        Returns:
            List of tree detections with bounding boxes and confidence scores
        """
        if not self.validate_image(image):
            logger.warning("Invalid image provided for tree detection")
            return []
        
        try:
            # Use trained ML model if available
            if self.ml_model.is_trained:
                detections = self.ml_model.detect_trees(image)
                logger.info(f"ML Model detected {len(detections)} trees")
                return detections
            else:
                # Fallback to CV detection
                processed_image = self.image_processor.preprocess_image(image)
                detections = self.tree_detector.detect_trees(processed_image)
                logger.info(f"CV fallback detected {len(detections)} trees")
                return detections
            
        except Exception as e:
            logger.error(f"Error in tree detection: {e}")
            return []
    
    def classify_health(self, tree_crop: np.ndarray, tree_id: int) -> HealthClassification:
        """
        Classify the health status of a detected tree using trained ML model.
        
        Args:
            tree_crop: Cropped image of individual tree
            tree_id: Unique identifier for the tree
            
        Returns:
            Health classification with status and confidence
        """
        try:
            # Use trained ML model if available
            if self.ml_model.is_trained:
                return self.ml_model.classify_health(tree_crop)
            else:
                # Fallback to CV classification
                return self.health_classifier.classify_health(tree_crop, tree_id)
                
        except Exception as e:
            logger.error(f"Error in health classification for tree {tree_id}: {e}")
            from models.data_structures import TreeStatus
            return HealthClassification(
                status=TreeStatus.ALIVE,
                confidence=0.0
            )
    
    def extract_metadata(self, image_path: str) -> ImageMetadata:
        """
        Extract metadata from image file.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Image metadata including GPS coordinates if available
        """
        return self.image_processor.extract_metadata(image_path)
    
    def process_image(self, image_path: str, patch_id: str) -> ProcessingResult:
        """
        Process complete drone image through the ML pipeline.
        
        Args:
            image_path: Path to the drone image
            patch_id: Identifier for the forest patch
            
        Returns:
            Complete processing result with all tree analyses
        """
        start_time = time.time()
        
        try:
            logger.info(f"Starting processing for patch {patch_id}: {image_path}")
            
            # Validate image file
            if not self.image_processor.validate_image_file(image_path):
                raise ValueError(f"Invalid image file: {image_path}")
            
            # Extract metadata
            metadata = self.extract_metadata(image_path)
            
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            # Detect trees
            detections = self.detect_trees(image)
            
            # Process each detected tree
            tree_results = []
            for detection in detections:
                try:
                    # Crop tree region
                    tree_crop = self.crop_tree_region(image, detection, padding=20)
                    
                    # Classify health
                    classification = self.classify_health(tree_crop, detection.tree_id)
                    
                    # Create tree result
                    tree_result = TreeResult.from_detection_and_classification(
                        detection=detection,
                        classification=classification,
                        gps_coords=metadata.gps_coords
                    )
                    
                    tree_results.append(tree_result)
                    
                except Exception as e:
                    logger.warning(f"Error processing tree {detection.tree_id}: {e}")
                    continue
            
            processing_time = time.time() - start_time
            
            result = ProcessingResult(
                patch_id=patch_id,
                image_metadata=metadata,
                tree_results=tree_results,
                processing_time=processing_time,
                timestamp=datetime.utcnow()
            )
            
            logger.info(
                f"Completed processing for patch {patch_id}: "
                f"{len(tree_results)} trees analyzed in {processing_time:.2f}s"
            )
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error processing image {image_path}: {e}")
            
            # Return empty result on error
            return ProcessingResult(
                patch_id=patch_id,
                image_metadata=ImageMetadata(
                    filename=os.path.basename(image_path),
                    file_size=0,
                    dimensions=(0, 0),
                    format='UNKNOWN'
                ),
                tree_results=[],
                processing_time=processing_time,
                timestamp=datetime.utcnow()
            )
    
    def is_loaded(self) -> bool:
        """
        Check if ML models are properly loaded.
        
        Returns:
            True if models are loaded and ready for processing
        """
        return self._is_loaded
    
    def process_batch(self, image_paths: List[str], patch_ids: List[str]) -> List[ProcessingResult]:
        """
        Process multiple images in batch.
        
        Args:
            image_paths: List of image file paths
            patch_ids: List of corresponding patch identifiers
            
        Returns:
            List of processing results
        """
        if len(image_paths) != len(patch_ids):
            raise ValueError("Number of image paths must match number of patch IDs")
        
        results = []
        for image_path, patch_id in zip(image_paths, patch_ids):
            try:
                result = self.process_image(image_path, patch_id)
                results.append(result)
            except Exception as e:
                logger.error(f"Error in batch processing for {image_path}: {e}")
                continue
        
        return results
    
    def get_system_info(self) -> dict:
        """
        Get system information and status.
        
        Returns:
            Dictionary with system information
        """
        base_info = {
            'processor_type': 'ForestMLProcessor',
            'is_loaded': self.is_loaded(),
            'max_file_size': settings.max_file_size,
            'processing_timeout': settings.processing_timeout
        }
        
        # Add ML model info if available
        if hasattr(self, 'ml_model') and self.ml_model:
            base_info.update(self.ml_model.get_model_info())
        else:
            base_info.update({
                'detection_threshold': settings.detection_confidence_threshold,
                'classification_threshold': settings.classification_confidence_threshold,
                'gemini_available': False
            })
        
        return base_info