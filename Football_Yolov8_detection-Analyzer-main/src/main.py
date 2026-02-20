"""
Main script for Football YOLO Analysis
"""
import cv2
import numpy as np
import argparse
from tqdm import tqdm
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.detection import FootballDetector
from src.team_classification import ColorBasedTeamClassifier, VisionBasedTeamClassifier
from src.tracking import PlayerTracker
from src.analytics import FootballAnalytics
from src.visualization import FootballVisualizer
from src.utils import get_video_properties, get_bbox_center, get_player_feet_position, calculate_homography


def process_video_with_team_classification(video_path: str, output_path: str = None,
                                          classification_method: str = None,
                                          use_smoothing: bool = True,
                                          homography_points: tuple = None):
    """
    Process video with team classification and analytics.
    
    Args:
        video_path: Path to input video
        output_path: Path to save output video
        classification_method: "color" or "vision"
        use_smoothing: Whether to use label smoothing
        homography_points: Tuple of (frame_points, template_points) for pitch mapping
    """
    # Initialize components
    detector = FootballDetector()
    classification_method = classification_method or config.TEAM_CLASSIFICATION_METHOD
    
    if classification_method == "vision":
        team_classifier = VisionBasedTeamClassifier()
    else:
        team_classifier = ColorBasedTeamClassifier()
    
    tracker = PlayerTracker() if use_smoothing else None
    
    # Get video properties
    props = get_video_properties(video_path)
    fps = props['fps']
    width = props['width']
    height = props['height']
    frame_count = props['frame_count']
    
    # Initialize analytics
    homography_matrix = None
    if homography_points:
        frame_points, template_points = homography_points
        homography_matrix = calculate_homography(
            np.array(frame_points, dtype=np.float32),
            np.array(template_points, dtype=np.float32)
        )
    
    analytics = FootballAnalytics(fps, homography_matrix)
    
    # Setup output video
    if output_path is None:
        output_path = f"{config.OUTPUT_DIR}/output_team_classified.mp4"
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print(f"\n🎞️ Processing video: {frame_count} frames, {fps:.2f} fps, {width}x{height}")
    
    # Step 1: Train team classifier if using vision method
    if classification_method == "vision":
        print("\n📊 Training team classifier...")
        samples = detector.sample_frames_for_training(video_path, num_samples=100)
        
        all_crops = []
        for _, frame, detections in samples:
            player_crops = detector.extract_player_crops(frame, detections)
            for crop, _ in player_crops:
                if crop.size > 0 and (crop.shape[0] * crop.shape[1]) > config.MIN_CROP_AREA:
                    all_crops.append(crop)
        
        print(f"Found {len(all_crops)} player crops for training.")
        team_classifier.fit(all_crops)
    
    # Step 2: Auto-detect team colors if using color method
    elif classification_method == "color":
        print("\n🎨 Auto-detecting team colors...")
        samples = detector.sample_frames_for_training(video_path, num_samples=30)
        
        all_crops = []
        for _, frame, detections in samples:
            player_crops = detector.extract_player_crops(frame, detections)
            for crop, _ in player_crops:
                if crop.size > 0:
                    all_crops.append(crop)
        
        team_a_color, team_b_color = team_classifier.auto_detect_team_colors(all_crops)
        team_classifier.team_a_color = team_a_color
        team_classifier.team_b_color = team_b_color
        print(f"Team A color: {team_a_color}")
        print(f"Team B color: {team_b_color}")
    
    # Step 3: Process video
    print("\n🚀 Processing video frames...")
    cap = cv2.VideoCapture(video_path)
    
    for frame_idx in tqdm(range(frame_count), desc="Processing"):
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect objects
        detections = detector.detect_frame(frame, verbose=False)
        
        # Classify teams for players
        player_teams = []
        player_crops_list = []
        player_boxes_list = []
        
        for i, (box, label) in enumerate(zip(detections['boxes'], detections['labels'])):
            if label.lower() == "player":
                x1, y1, x2, y2 = box
                crop = frame[y1:y2, x1:x2]
                
                if crop.size > 0:
                    player_crops_list.append(crop)
                    player_boxes_list.append((i, box))
        
        # Classify teams
        if player_crops_list:
            if classification_method == "vision":
                team_labels = team_classifier.predict(player_crops_list)
                for label in team_labels:
                    team = "Team A" if label == 0 else "Team B"
                    player_teams.append(team)
            else:
                for crop in player_crops_list:
                    color = team_classifier.get_dominant_jersey_color(crop)
                    if color != (0, 0, 0):
                        team = team_classifier.classify_team(color)
                    else:
                        team = "Team A"  # Default
                    player_teams.append(team)
        
        # Apply smoothing if enabled
        if tracker:
            smoothed_teams = []
            player_ids_list = []
            for (idx, box), team in zip(player_boxes_list, player_teams):
                center = get_bbox_center(box)
                smooth_team, player_id = tracker.get_smooth_label(center, team, frame_idx)
                smoothed_teams.append((idx, smooth_team, player_id))
                player_ids_list.append(player_id)
            
            # Create mapping from detection index to smoothed team
            team_map = {idx: team for idx, team, _ in smoothed_teams}
            # Update player_teams with smoothed teams
            for i, (idx, _, _) in enumerate(smoothed_teams):
                player_teams[i] = team_map[idx]
        else:
            player_ids_list = list(range(len(player_teams)))
        
        # Annotate frame
        annotated_frame = frame.copy()
        player_idx = 0
        
        for i, (box, label) in enumerate(zip(detections['boxes'], detections['labels'])):
            x1, y1, x2, y2 = box
            
            if label.lower() == "player" and player_idx < len(player_teams):
                team = player_teams[player_idx]
                player_id = player_ids_list[player_idx] if player_ids_list else None
                
                # Color based on team
                color = (0, 0, 255) if team == "Team A" else (255, 0, 0)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated_frame, team, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Add to analytics
                video_pos = get_player_feet_position(box)
                analytics.add_detection(frame_idx, "player", player_id, team, 
                                     video_pos, box)
                player_idx += 1
            else:
                # Non-player objects
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Add to analytics
                center = get_bbox_center(box)
                analytics.add_detection(frame_idx, label, None, None, center, box)
        
        out.write(annotated_frame)
    
    cap.release()
    out.release()
    print(f"\n✅ Processing complete! Output saved: {output_path}")
    
    # Generate analytics
    print("\n📊 Generating analytics...")
    df = analytics.get_dataframe()
    
    # Calculate possession
    possession = analytics.calculate_possession(df)
    print(f"\nPossession:")
    print(f"  Team A: {possession['Team A']:.1f}%")
    print(f"  Team B: {possession['Team B']:.1f}%")
    
    # Calculate speed and distance
    df_with_stats = analytics.calculate_speed_and_distance(df)
    player_stats = analytics.get_player_statistics(df_with_stats)
    print(f"\nPlayer Statistics:")
    print(player_stats.head(10))
    
    # Identify passes
    passes = analytics.identify_passes(df)
    print(f"\nTotal passes identified: {len(passes)}")
    
    # Save analytics data
    df.to_csv(f"{config.OUTPUT_DIR}/detections.csv", index=False)
    player_stats.to_csv(f"{config.OUTPUT_DIR}/player_stats.csv", index=False)
    
    # Generate visualizations
    print("\n📈 Generating visualizations...")
    visualizer = FootballVisualizer()
    
    if 'pitch_x' in df.columns or 'video_pos_x' in df.columns:
        visualizer.plot_team_heatmap(df, "Team A", 
                                   f"{config.OUTPUT_DIR}/team_a_heatmap.png")
        visualizer.plot_team_heatmap(df, "Team B", 
                                   f"{config.OUTPUT_DIR}/team_b_heatmap.png")
        
        if passes:
            visualizer.plot_pass_network(passes, df, 
                                       f"{config.OUTPUT_DIR}/pass_network.png")
    
    if 'speed' in df_with_stats.columns:
        visualizer.plot_speed_distribution(df_with_stats, 
                                         f"{config.OUTPUT_DIR}/speed_distribution.png")
    
    if not player_stats.empty:
        visualizer.plot_distance_bar(player_stats, 
                                    f"{config.OUTPUT_DIR}/distance_bar.png")
        visualizer.plot_speed_vs_distance(player_stats, 
                                         f"{config.OUTPUT_DIR}/speed_vs_distance.png")
    
    print(f"\n✅ All outputs saved to {config.OUTPUT_DIR}/")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Football YOLO Analysis")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--output", type=str, default=None, help="Path to output video")
    parser.add_argument("--model", type=str, default=None, help="Path to YOLO model")
    parser.add_argument("--method", type=str, choices=["color", "vision"], 
                       default=None, help="Team classification method")
    parser.add_argument("--no-smoothing", action="store_true", 
                       help="Disable label smoothing")
    parser.add_argument("--conf", type=float, default=None, 
                       help="Confidence threshold")
    
    args = parser.parse_args()
    
    # Update config if provided
    if args.model:
        config.MODEL_PATH = args.model
    if args.method:
        config.TEAM_CLASSIFICATION_METHOD = args.method
    if args.conf:
        config.DEFAULT_CONFIDENCE = args.conf
    
    # Process video
    process_video_with_team_classification(
        args.video,
        args.output,
        args.method,
        not args.no_smoothing
    )


if __name__ == "__main__":
    main()

