# ⚽ Football YOLO Analysis

A comprehensive football video analysis system using YOLOv8 for player detection, team classification, tracking, and advanced analytics. This project combines computer vision, machine learning, and sports analytics to provide detailed insights into football matches.

![Team Classification Demo](README_assets/output_team_classified.gif)

## 📋 Table of Contents

- [Features](#-features)
- [Technologies Used](#-technologies-used)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Techniques & Methodology](#-techniques--methodology)
- [Results](#-results)
- [Contributing](#-contributing)
- [License](#-license)

## ✨ Features

### 🎯 Core Capabilities

- **Player Detection**: YOLOv8-based detection of players, goalkeepers, referees, and ball
- **Team Classification**: Two advanced methods for team identification
  - **Color-based Classification**: Extracts jersey colors using K-means clustering
  - **Vision-based Classification**: Uses SigLIP vision model with UMAP dimensionality reduction
- **Player Tracking**: Spatial-temporal smoothing for stable team labels across frames
- **Advanced Analytics**:
  - Ball possession statistics
  - Player speed and distance covered
  - Pass network identification
  - Team heatmaps
  - Tactical analysis

### 📊 Analytics & Visualization

- Real-time video processing with team classification
- Player movement tracking and analysis
- Possession percentage calculation
- Pass network visualization
- Team position heatmaps
- Speed and distance statistics
- Pitch coordinate mapping for tactical analysis

## 🛠 Technologies Used

### Computer Vision & Deep Learning

- **YOLOv8 (Ultralytics)**: State-of-the-art object detection model
  - Pre-trained on COCO dataset
  - Fine-tuned on football-specific dataset
  - Real-time inference capabilities

- **SigLIP (Google)**: Vision-language model for feature extraction
  - Base model: `google/siglip-base-patch16-224`
  - Used for advanced team classification
  - Extracts rich visual features from player crops

### Machine Learning & Clustering

- **K-Means Clustering (scikit-learn)**: Team color clustering
  - Automatic team color detection
  - K=2 clustering for two-team separation
  - RGB color space analysis

- **UMAP (Uniform Manifold Approximation and Projection)**: Dimensionality reduction
  - Reduces SigLIP embeddings from 768D to 3D
  - Preserves local and global structure
  - Enables effective clustering in lower dimensions

### Image Processing

- **OpenCV**: Video processing and image manipulation
  - Video frame extraction
  - Color space conversion (BGR, HSV, RGB)
  - Homography transformation for pitch mapping
  - Image filtering and masking

- **PIL/Pillow**: Image format conversion
  - CV2 to PIL conversion for model input
  - Image preprocessing

### Data Analysis & Visualization

- **Pandas**: Data manipulation and analysis
  - Detection data storage
  - Statistical calculations
  - Time-series analysis

- **NumPy**: Numerical computations
  - Array operations
  - Distance calculations
  - Matrix transformations

- **Matplotlib & Seaborn**: Data visualization
  - Heatmaps
  - Statistical plots
  - Pass network diagrams

- **scipy**: Scientific computing
  - Spatial distance calculations
  - Statistical functions

### Tracking & Smoothing

- **Spatial-Temporal Smoothing**: Custom implementation
  - Deque-based label history
  - Spatial proximity matching
  - Frame memory management
  - Reduces label flickering

### Other Technologies

- **Supervision**: Computer vision utilities
- **Transformers (Hugging Face)**: Model loading and inference
- **tqdm**: Progress bars
- **Jupyter Notebooks**: Interactive development and analysis

## 📁 Project Structure

```
Football_Yolo_Analysis/
├── src/                          # Source code modules
│   ├── __init__.py              # Package initialization
│   ├── config.py                # Configuration settings
│   ├── detection.py             # YOLO detection module
│   ├── team_classification.py   # Team classification methods
│   ├── tracking.py              # Player tracking and smoothing
│   ├── analytics.py             # Analytics calculations
│   ├── visualization.py         # Visualization functions
│   ├── utils.py                 # Utility functions
│   └── main.py                  # Main entry point (CLI)
├── notebooks/                   # Jupyter notebooks
│   ├── Untitled10 (1).ipynb    # Basic detection notebook
│   └── Untitled16.ipynb        # Model training notebook
├── outputs/                     # Output files (videos, CSVs, plots)
├── README_assets/              # README images and GIFs
├── .gitignore                   # Git ignore rules
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for faster processing)
- 8GB+ RAM

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/Football_Yolo_Analysis.git
cd Football_Yolo_Analysis
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Download Model Weights

Download the YOLO model weights (`Best.pt`) and place it in the project root directory. The model file is not included in the repository due to size constraints.

## 💻 Usage

### Using Jupyter Notebooks

1. **Basic Detection** (`notebooks/Untitled10 (1).ipynb`):
   ```python
   from src.detection import FootballDetector
   
   detector = FootballDetector(model_path="Best.pt")
   detections = detector.detect_video("video.mp4", "output.mp4")
   ```

2. **Team Classification**:
   ```python
   from src.team_classification import ColorBasedTeamClassifier
   
   classifier = ColorBasedTeamClassifier()
   team = classifier.classify_team(jersey_color)
   ```

### Using Command Line

```bash
# Basic usage
python src/main.py --video path/to/video.mp4

# Advanced usage with vision-based classification
python src/main.py \
    --video path/to/video.mp4 \
    --output path/to/output.mp4 \
    --model path/to/model.pt \
    --method vision \
    --conf 0.25
```

### Command Line Arguments

- `--video`: Path to input video file (required)
- `--output`: Path to save output video (optional)
- `--model`: Path to YOLO model file (optional, defaults to `Best.pt`)
- `--method`: Team classification method - `color` or `vision` (optional)
- `--conf`: Confidence threshold for detection (optional, default: 0.25)
- `--no-smoothing`: Disable label smoothing (optional)

## 🔬 Techniques & Methodology

### 1. Player Detection

**Technology**: YOLOv8 (You Only Look Once version 8)

**Process**:
- Load pre-trained YOLOv8 model fine-tuned on football dataset
- Process video frame-by-frame
- Detect objects: players, goalkeepers, referees, ball
- Extract bounding boxes with confidence scores

**Key Parameters**:
- Confidence threshold: 0.25 (optimized for ball detection)
- Image size: 640x640 (training), variable (inference)
- Non-maximum suppression (NMS) for duplicate removal

### 2. Team Classification

#### Method 1: Color-Based Classification

**Technologies**: OpenCV, K-Means Clustering, NumPy

**Process**:
1. **Jersey Color Extraction**:
   - Crop player bounding box
   - Focus on upper half (jersey area)
   - Convert to HSV color space
   - Remove grass (green) using color masking
   - Apply K-means clustering (k=3) to find dominant colors

2. **Team Color Detection**:
   - Sample 30 frames from video
   - Extract jersey colors from all detected players
   - Apply K-means clustering (k=2) to identify two team colors
   - Store team color centroids

3. **Classification**:
   - Extract dominant jersey color for each player
   - Calculate Euclidean distance to team color centroids
   - Assign to closest team

**Advantages**:
- Fast and lightweight
- No additional model required
- Works well with distinct jersey colors

#### Method 2: Vision-Based Classification

**Technologies**: SigLIP, UMAP, K-Means, Transformers

**Process**:
1. **Feature Extraction**:
   - Use SigLIP vision model to extract embeddings
   - Process player crops in batches (batch_size=32)
   - Average pool hidden states to get 768D feature vectors

2. **Dimensionality Reduction**:
   - Apply UMAP to reduce 768D → 3D
   - Preserves local and global structure
   - Enables effective clustering

3. **Clustering**:
   - Apply K-means (k=2) on UMAP projections
   - Fit on 100+ sampled player crops
   - Predict team labels for all players

**Advantages**:
- More robust to lighting and color variations
- Uses semantic features, not just color
- Better for similar jersey colors

### 3. Player Tracking & Smoothing

**Technology**: Custom spatial-temporal smoothing algorithm

**Process**:
1. **Spatial Matching**:
   - Calculate player center position (x, y)
   - Match players across frames using spatial proximity
   - Maximum distance threshold: 75 pixels

2. **Temporal Smoothing**:
   - Maintain label history buffer (deque, maxlen=5)
   - Track last 10 frames per player
   - Use majority voting for stable labels

3. **Label Assignment**:
   - If player matched: update position, append label, return majority
   - If new player: create new entry with current label

**Benefits**:
- Reduces label flickering
- Handles occlusions and missed detections
- Improves visual consistency

### 4. Analytics

#### Possession Calculation

**Technology**: scipy.spatial.distance

**Process**:
- For each frame, find ball position
- Calculate distance to all players
- Assign possession to closest player (within threshold: 50 pixels)
- Aggregate by team across all frames
- Calculate percentage: `(team_frames / total_frames) * 100`

#### Speed & Distance Analysis

**Technologies**: Pandas, NumPy

**Process**:
1. **Displacement Calculation**:
   - Sort detections by player_id and frame
   - Calculate dx, dy between consecutive frames
   - Compute Euclidean distance: `sqrt(dx² + dy²)`

2. **Speed Calculation**:
   - Speed = distance_per_frame × fps
   - Units: pixels/second

3. **Cumulative Distance**:
   - Sum distances for each player
   - Track total distance covered

#### Pass Network Identification

**Process**:
1. Identify possession events per frame
2. Track possession changes between frames
3. Filter passes:
   - Same team players
   - Minimum distance: 20 pixels
   - Sequential frame possession
4. Extract passer and receiver positions
5. Visualize as directed graph on pitch

### 5. Pitch Mapping

**Technology**: OpenCV Homography Transformation

**Process**:
1. Define 4 corresponding points:
   - Template pitch image
   - Video frame
2. Calculate homography matrix using `cv2.findHomography()`
3. Transform all player positions to pitch coordinates
4. Enable tactical analysis on 2D pitch

### 6. Visualization

**Technologies**: Matplotlib, Seaborn

**Visualizations**:
- **Team Heatmaps**: KDE plots showing player position density
- **Pass Networks**: Directed arrows showing pass directions
- **Speed Distributions**: Histograms of player speeds
- **Distance Bar Charts**: Total distance per player
- **Speed vs Distance**: Scatter plots for analysis

## 📊 Results

### Detection Performance

- **Player Detection**: mAP@50: 0.981, mAP@50-95: 0.696
- **Goalkeeper Detection**: mAP@50: 0.932, mAP@50-95: 0.597
- **Ball Detection**: mAP@50: 0.371, mAP@50-95: 0.128
- **Referee Detection**: mAP@50: 0.875, mAP@50-95: 0.530

### Classification Accuracy

- **Color-based**: ~85-90% accuracy (depends on jersey color distinctness)
- **Vision-based**: ~90-95% accuracy (more robust)

### Output Files

All outputs are saved to the `outputs/` directory:

- `output_detected.mp4`: Annotated video with detections
- `output_team_classified.mp4`: Video with team labels
- `detections.csv`: All detection data
- `player_stats.csv`: Player statistics
- `team_a_heatmap.png`: Team A position heatmap
- `team_b_heatmap.png`: Team B position heatmap
- `pass_network.png`: Pass network visualization
- `speed_distribution.png`: Speed distribution histogram
- `distance_bar.png`: Distance covered per player
- `speed_vs_distance.png`: Speed vs distance scatter plot

## 🎓 Model Training

The project includes a training notebook (`notebooks/Untitled16.ipynb`) for fine-tuning YOLOv8 on custom football datasets.

### Training Process

1. **Dataset**: Roboflow football players detection dataset
2. **Base Model**: YOLOv8s (small variant)
3. **Training Parameters**:
   - Epochs: 30 (initial), 50 (fine-tuning)
   - Image size: 640 (initial), 960 (fine-tuning)
   - Batch size: 16 (initial), 8 (fine-tuning)
   - Augmentations: Color, geometric, multi-scale

### Fine-tuning Improvements

- **Precision**: 0.868 → 0.878 (+1.2%)
- **Recall**: 0.736 → 0.823 (+11.8%)
- **mAP@50**: 0.790 → 0.852 (+7.8%)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is provided as-is for educational and research purposes. Please ensure you have proper licenses for any datasets or models you use.

## 🙏 Acknowledgments

- **Ultralytics** for YOLOv8
- **Google** for SigLIP model
- **Roboflow** for the football detection dataset
- **OpenCV** community for excellent computer vision tools

## 📧 Contact

For questions or suggestions, please open an issue on GitHub.

---

**Note**: Model weights (`Best.pt`) are not included in this repository due to size constraints. Please download them separately or train your own model using the provided training notebook.
