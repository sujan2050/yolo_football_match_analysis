"""
Visualization Module for Football Video Analysis
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Optional, Dict
import pandas as pd
from . import config


class FootballVisualizer:
    """Visualization engine for football analytics."""
    
    def __init__(self, pitch_template_path: Optional[str] = None,
                 template_extent: Optional[List[float]] = None):
        """
        Initialize visualizer.
        
        Args:
            pitch_template_path: Path to 2D pitch template image
            template_extent: Extent for pitch image [x_min, x_max, y_max, y_min]
        """
        self.pitch_template_path = pitch_template_path or config.PITCH_TEMPLATE_PATH
        self.template_extent = template_extent
        self.pitch_image = None
        
        if self.pitch_template_path:
            self.pitch_image = plt.imread(self.pitch_template_path)
            if self.template_extent is None:
                h, w = self.pitch_image.shape[:2]
                self.template_extent = [0, w, h, 0]
    
    def plot_team_heatmap(self, df: pd.DataFrame, team: str, 
                          save_path: Optional[str] = None) -> None:
        """
        Plot heatmap for a team's player positions.
        
        Args:
            df: DataFrame with player positions
            team: Team name ("Team A" or "Team B")
            save_path: Optional path to save figure
        """
        team_df = df[(df['type'] == 'player') & (df['team'] == team)]
        
        if team_df.empty:
            print(f"No data for {team} heatmap.")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Draw pitch if available
        if self.pitch_image is not None:
            ax.imshow(self.pitch_image, extent=self.template_extent)
            xlim = [self.template_extent[0], self.template_extent[1]]
            ylim = [self.template_extent[3], self.template_extent[2]]
        else:
            # Use data range
            xlim = [df['pitch_x'].min(), df['pitch_x'].max()] if 'pitch_x' in df.columns else [df['video_pos_x'].min(), df['video_pos_x'].max()]
            ylim = [df['pitch_y'].min(), df['pitch_y'].max()] if 'pitch_y' in df.columns else [df['video_pos_y'].min(), df['video_pos_y'].max()]
        
        # Determine coordinate columns
        if 'pitch_x' in team_df.columns:
            x_col, y_col = 'pitch_x', 'pitch_y'
        else:
            x_col, y_col = 'video_pos_x', 'video_pos_y'
        
        # Plot heatmap
        cmap = "Reds" if team == "Team A" else "Blues"
        sns.kdeplot(
            x=team_df[x_col],
            y=team_df[y_col],
            fill=True,
            thresh=0.05,
            alpha=0.5,
            cmap=cmap,
            ax=ax
        )
        
        ax.set_title(f"{team} Heatmap", fontsize=16)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        
        plt.show()
    
    def plot_pass_network(self, passes: List[Tuple], df: pd.DataFrame,
                         save_path: Optional[str] = None) -> None:
        """
        Plot pass network visualization.
        
        Args:
            passes: List of pass tuples (passer_id, receiver_id, passer_pos, receiver_pos, team)
            df: DataFrame with player positions
            save_path: Optional path to save figure
        """
        if not passes:
            print("No passes to visualize.")
            return
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Draw pitch if available
        if self.pitch_image is not None:
            ax.imshow(self.pitch_image, extent=self.template_extent)
            xlim = [self.template_extent[0], self.template_extent[1]]
            ylim = [self.template_extent[3], self.template_extent[2]]
        else:
            # Use data range
            if 'pitch_x' in df.columns:
                xlim = [df['pitch_x'].min(), df['pitch_x'].max()]
                ylim = [df['pitch_y'].min(), df['pitch_y'].max()]
            else:
                xlim = [df['video_pos_x'].min(), df['video_pos_x'].max()]
                ylim = [df['video_pos_y'].min(), df['video_pos_y'].max()]
        
        # Draw passes
        for p1, p2, loc1, loc2, team in passes:
            color = 'red' if team == 'Team A' else 'blue'
            ax.annotate("", xy=loc2, xytext=loc1,
                       arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
        
        ax.set_title("Pass Network", fontsize=16)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        
        plt.show()
    
    def plot_speed_distribution(self, df: pd.DataFrame,
                               save_path: Optional[str] = None) -> None:
        """
        Plot histogram of player speeds.
        
        Args:
            df: DataFrame with speed column
            save_path: Optional path to save figure
        """
        if 'speed' not in df.columns:
            print("No speed data available.")
            return
        
        plt.figure(figsize=(10, 6))
        sns.histplot(df['speed'], kde=True, bins=50)
        plt.title('Distribution of Player Speeds')
        plt.xlabel('Speed')
        plt.ylabel('Frequency')
        plt.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        
        plt.show()
    
    def plot_distance_bar(self, player_stats: pd.DataFrame,
                         save_path: Optional[str] = None) -> None:
        """
        Plot bar chart of total distance covered per player.
        
        Args:
            player_stats: DataFrame with player statistics
            save_path: Optional path to save figure
        """
        if 'total_distance' not in player_stats.columns:
            print("No distance data available.")
            return
        
        plt.figure(figsize=(12, 7))
        sns.barplot(x='player_id', y='total_distance', data=player_stats)
        plt.title('Total Distance Covered per Player')
        plt.xlabel('Player ID')
        plt.ylabel('Total Distance')
        plt.xticks(rotation=90)
        plt.grid(alpha=0.3, axis='y')
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        
        plt.show()
    
    def plot_speed_vs_distance(self, player_stats: pd.DataFrame,
                               save_path: Optional[str] = None) -> None:
        """
        Plot scatter plot of average speed vs total distance.
        
        Args:
            player_stats: DataFrame with player statistics
            save_path: Optional path to save figure
        """
        if 'average_speed' not in player_stats.columns or 'total_distance' not in player_stats.columns:
            print("Missing required columns for scatter plot.")
            return
        
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x='average_speed', y='total_distance', 
                       hue='player_id', data=player_stats, 
                       palette='viridis', s=100)
        plt.title('Average Speed vs Total Distance per Player')
        plt.xlabel('Average Speed')
        plt.ylabel('Total Distance')
        plt.legend(title='Player ID', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300)
        
        plt.show()
    
    def draw_detections_on_frame(self, frame: np.ndarray, detections: Dict,
                                team_colors: Optional[Dict[str, Tuple[int, int, int]]] = None) -> np.ndarray:
        """
        Draw detections with team colors on frame.
        
        Args:
            frame: Input frame
            detections: Detection dictionary
            team_colors: Optional dict mapping team names to BGR colors
            
        Returns:
            Annotated frame
        """
        if team_colors is None:
            team_colors = {
                'Team A': (0, 0, 255),  # Red
                'Team B': (255, 0, 0)    # Blue
            }
        
        annotated = frame.copy()
        
        for box, label in zip(detections.get('boxes', []), detections.get('labels', [])):
            x1, y1, x2, y2 = box
            
            # Get team if available
            team = detections.get('teams', {}).get(len(detections['boxes']) - detections['boxes'].index(box) - 1, None)
            
            if label.lower() == "player" and team:
                color = team_colors.get(team, (0, 255, 0))
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                cv2.putText(annotated, team, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            else:
                # Non-player objects
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return annotated

