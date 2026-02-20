"""
Team Classification Module for Football Video Analysis
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from sklearn.cluster import KMeans
from . import config
from .utils import filter_valid_crops


class ColorBasedTeamClassifier:
    """Team classifier based on jersey color extraction."""
    
    def __init__(self, team_a_color: Tuple[int, int, int] = None, 
                 team_b_color: Tuple[int, int, int] = None):
        """
        Initialize color-based classifier.
        
        Args:
            team_a_color: RGB color for Team A
            team_b_color: RGB color for Team B
        """
        self.team_a_color = team_a_color or config.TEAM_A_COLOR
        self.team_b_color = team_b_color or config.TEAM_B_COLOR
    
    def get_dominant_color(self, image: np.ndarray, k: int = 2) -> Tuple[int, int, int]:
        """
        Extract dominant color from image using K-means clustering.
        
        Args:
            image: Input image
            k: Number of clusters
            
        Returns:
            Dominant color as RGB tuple
        """
        if image.size == 0:
            return (0, 0, 0)
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pixels = image_rgb.reshape((-1, 3))
        pixels = np.float32(pixels)
        
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, palette = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        _, counts = np.unique(labels, return_counts=True)
        dominant = palette[np.argmax(counts)]
        
        return tuple(map(int, dominant))
    
    def get_dominant_jersey_color(self, image: np.ndarray, k: int = 3) -> Tuple[int, int, int]:
        """
        Extract dominant jersey color from upper half of player image, removing grass.
        
        Args:
            image: Input player image
            k: Number of clusters
            
        Returns:
            Dominant jersey color as RGB tuple
        """
        if image.size == 0:
            return (0, 0, 0)
        
        h, w, _ = image.shape
        upper = image[:h//2, :]  # Upper half (jersey area)
        
        # Convert to HSV for better color filtering
        hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
        
        # Remove grass (green colors)
        lower_green = np.array([35, 40, 40])
        upper_green = np.array([85, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)
        inv_mask = cv2.bitwise_not(mask)
        filtered = cv2.bitwise_and(upper, upper, mask=inv_mask)
        
        # Reshape and filter out black pixels
        pixels = filtered.reshape((-1, 3))
        pixels = pixels[np.any(pixels != [0, 0, 0], axis=1)]
        
        if len(pixels) < 50:
            return (0, 0, 0)
        
        # K-means clustering
        pixels = np.float32(pixels)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, palette = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        _, counts = np.unique(labels, return_counts=True)
        dominant = palette[np.argmax(counts)]
        
        return tuple(map(int, dominant))
    
    def classify_team(self, color: Tuple[int, int, int]) -> str:
        """
        Classify team based on color distance.
        
        Args:
            color: RGB color to classify
            
        Returns:
            "Team A" or "Team B"
        """
        dist_a = np.linalg.norm(np.array(color) - np.array(self.team_a_color))
        dist_b = np.linalg.norm(np.array(color) - np.array(self.team_b_color))
        
        return "Team A" if dist_a < dist_b else "Team B"
    
    def auto_detect_team_colors(self, player_crops: List[np.ndarray]) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """
        Automatically detect team colors from player crops using K-means.
        
        Args:
            player_crops: List of player crop images
            
        Returns:
            Tuple of (team_a_color, team_b_color) as RGB tuples
        """
        team_colors = []
        
        for crop in player_crops:
            color = self.get_dominant_jersey_color(crop)
            if color != (0, 0, 0):
                team_colors.append(color)
        
        if len(team_colors) < 2:
            raise ValueError("Couldn't extract enough jersey colors. Try clearer frames.")
        
        # Use K-means to cluster into 2 teams
        kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
        kmeans.fit(team_colors)
        
        team_a_color = tuple(map(int, kmeans.cluster_centers_[0]))
        team_b_color = tuple(map(int, kmeans.cluster_centers_[1]))
        
        return team_a_color, team_b_color


class VisionBasedTeamClassifier:
    """Team classifier using SigLIP vision model with UMAP and K-means."""
    
    def __init__(self, model_path: str = None, device: str = None, batch_size: int = None):
        """
        Initialize vision-based classifier.
        
        Args:
            model_path: Path to SigLIP model
            device: Device to use ('cuda' or 'cpu')
            batch_size: Batch size for processing
        """
        try:
            from transformers import SiglipVisionModel, AutoProcessor
            import torch
            import umap
        except ImportError:
            raise ImportError("Please install required packages: transformers, torch, umap-learn")
        
        self.device = device or config.DEVICE
        self.batch_size = batch_size or config.BATCH_SIZE
        self.model_path = model_path or config.SIGLIP_MODEL_PATH
        
        # Load SigLIP model
        self.features_model = SiglipVisionModel.from_pretrained(self.model_path).to(self.device)
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        
        # Initialize reducer and cluster model
        self.reducer = umap.UMAP(n_components=config.UMAP_COMPONENTS, random_state=42)
        self.cluster_model = KMeans(n_clusters=config.KMEANS_CLUSTERS, random_state=42, n_init=10)
        
        self.is_fitted = False
    
    def extract_features(self, crops: List[np.ndarray]) -> np.ndarray:
        """
        Extract features from player crops using SigLIP.
        
        Args:
            crops: List of player crop images
            
        Returns:
            Feature embeddings array
        """
        import torch
        import supervision as sv
        from .utils import create_batches
        
        if not crops:
            return np.array([])
        
        # Convert to PIL images
        pil_crops = [sv.cv2_to_pillow(crop) for crop in crops]
        
        # Process in batches
        batches = create_batches(pil_crops, self.batch_size)
        features_list = []
        
        with torch.no_grad():
            for batch in batches:
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                outputs = self.features_model(**inputs)
                # Average pool the hidden states
                embeddings = torch.mean(outputs.last_hidden_state, dim=1).cpu().numpy()
                features_list.append(embeddings)
        
        return np.concatenate(features_list) if features_list else np.array([])
    
    def fit(self, crops: List[np.ndarray]) -> None:
        """
        Fit the classifier on training crops.
        
        Args:
            crops: List of player crop images for training
        """
        print("Extracting features for fitting...")
        features = self.extract_features(crops)
        
        if features.shape[0] < 10:
            raise ValueError(f"Not enough player crops to fit the model. Need at least 10, but found {features.shape[0]}.")
        
        print(f"Fitting UMAP reducer on {features.shape[0]} samples...")
        projections = self.reducer.fit_transform(features)
        
        print("Fitting KMeans cluster model...")
        self.cluster_model.fit(projections)
        
        self.is_fitted = True
        print("TeamClassifier fit complete.")
    
    def predict(self, crops: List[np.ndarray]) -> np.ndarray:
        """
        Predict team labels for crops.
        
        Args:
            crops: List of player crop images
            
        Returns:
            Array of team labels (0 or 1)
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before prediction. Call fit() first.")
        
        if len(crops) == 0:
            return np.array([])
        
        features = self.extract_features(crops)
        projections = self.reducer.transform(features)
        labels = self.cluster_model.predict(projections)
        
        return labels
    
    def predict_single(self, crop: np.ndarray) -> str:
        """
        Predict team for a single crop.
        
        Args:
            crop: Single player crop image
            
        Returns:
            "Team A" or "Team B"
        """
        labels = self.predict([crop])
        return "Team A" if labels[0] == 0 else "Team B"

