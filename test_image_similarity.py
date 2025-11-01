#!/usr/bin/env python3
"""
CLIP Image Similarity Test Script

This script evaluates how well CLIP embeddings work for image similarity
by comparing test images against reference images in the "My Photos" album.
It generates a comprehensive visual report with similarity scores and comparisons.
"""

import os
import sys
import argparse
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional
from PIL import Image as PILImage
from sqlalchemy import select
import math

from vectorstore import vector_store
from database import get_db, Album, Image as DBImage, get_session
from model import MediaItem
from gpicker import download_media_items

class SimilarityTester:
    def __init__(self):
        """Initialize the similarity tester"""
        self.reference_album_name = "My Photos"
        self.reference_album_id = None
        self.reference_images = []
        self.report_dir = f"similarity_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.report_file = os.path.join(self.report_dir, "similarity_report.md")
        self.download_dir = os.path.join(self.report_dir, "images")
        self.test_images_dir = None
        self.vector_store = vector_store  # Assuming vector_store is already initialized
    
    def setup(self, test_images_dir: str):
        """
        Set up the tester with directories and reference album
        
        Args:
            test_images_dir: Directory containing test images
        """
        print(f"\n===== CLIP Image Similarity Test =====")
        
        # Set test images directory
        self.test_images_dir = test_images_dir
        print(f"Test images directory: {self.test_images_dir}")
        
        # Create report directories
        os.makedirs(self.report_dir, exist_ok=True)
        os.makedirs(self.download_dir, exist_ok=True)
        os.makedirs(os.path.join(self.download_dir, "reference"), exist_ok=True)
        os.makedirs(os.path.join(self.download_dir, "test"), exist_ok=True)
        print(f"Report will be saved to: {self.report_dir}")
        
        # Get reference album
        self._get_reference_album()
        
        # Initialize report file
        self._init_report()
        
    def _get_reference_album(self):
        """Get the reference album ('My Photos') from the database"""
        try:
            db = next(get_db())
            reference_album = db.query(Album).filter(Album.title == self.reference_album_name).first()
            
            if not reference_album:
                print(f"Error: Reference album '{self.reference_album_name}' not found in database.")
                sys.exit(1)
                
            self.reference_album_id = reference_album.id
            print(f"Found reference album: {self.reference_album_name} (ID: {self.reference_album_id}) with {reference_album.item_count} images")
            
            # Get all images from reference album
            session = next(get_session())
            reference_images_query = select(DBImage).where(DBImage.album_id == self.reference_album_id)
            db_images = list(session.exec(reference_images_query).all())
            
            self.reference_images = [MediaItem.from_db(img[0]) for img in db_images]
            print(f"Loaded {len(self.reference_images)} reference images")
            
            # Download reference images for report
            # self._download_reference_images()
            
        except Exception as e:
            print(f"Error getting reference album: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    def _download_reference_images(self):
        """Download reference images for inclusion in the report"""
        ref_dir = os.path.join(self.download_dir, "reference")
        print(f"Downloading reference images to {ref_dir}...")
        
        downloaded = download_media_items(self.reference_images, ref_dir)
        print(f"Downloaded {len(downloaded)} reference images")
    
    def _init_report(self):
        """Initialize the similarity report markdown file"""
        with open(self.report_file, 'w') as f:
            f.write("# CLIP Image Similarity Test Report\n\n")
            f.write(f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"**Reference Album:** {self.reference_album_name} ({len(self.reference_images)} images)\n\n")
            f.write(f"**Test Images Directory:** {self.test_images_dir}\n\n")
            f.write("## Similarity Scores\n\n")
            f.write("This report shows how well CLIP embeddings perform for image similarity search.\n")
            f.write("Each test image is compared against all reference images in the 'My Photos' album.\n\n")
    
    def _append_to_report(self, content: str):
        """Append content to the report file"""
        with open(self.report_file, 'a') as f:
            f.write(content)
    
    def process_test_images(self):
        """Process all test images and calculate similarity to reference images"""
        # Get all image files from test directory
        test_images = []
        for filename in os.listdir(self.test_images_dir):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')):
                test_images.append(os.path.join(self.test_images_dir, filename))
        
        print(f"Found {len(test_images)} test images")
        if not test_images:
            print("No test images found. Please check the test directory.")
            sys.exit(1)
        
        # Process each test image
        for i, test_image_path in enumerate(test_images):
            print(f"Processing test image {i+1}/{len(test_images)}: {os.path.basename(test_image_path)}")
            
            # Copy test image to report directory
            test_filename = os.path.basename(test_image_path)
            test_copy_path = os.path.join(self.download_dir, "test", test_filename)
            shutil.copy2(test_image_path, test_copy_path)
            
            # Calculate similarity scores
            similarities = self._calculate_similarity(test_image_path)
            
            # Add to report
            self._report_test_image_results(test_filename, similarities)
    
    def _calculate_similarity(self, test_image_path: str) -> List[Dict[str, Any]]:
        """
        Calculate similarity between test image and all reference images
        
        Args:
            test_image_path: Path to the test image
            
        Returns:
            List of dictionaries with similarity scores and reference image info
        """
        # Get embedding for test image
        test_embedding = self.vector_store.process_image(test_image_path)
        if test_embedding is None:
            print(f"Warning: Could not generate embedding for {test_image_path}")
            return []
        
        # Calculate similarity with each reference image
        similarities = []
        for ref_image in self.reference_images:
            
            # Calculate cosine similarity
            ref_embedding = np.array(ref_image.embedding)
            similarity = 1 - self._cosine_distance(test_embedding, ref_embedding)
            
            similarities.append({
                "reference_image": ref_image,
                "similarity": float(similarity),
                "filename": ref_image.filename
            })
        
        # Sort by similarity (highest first)
        similarities.sort(key=lambda x: x["similarity"], reverse=True)
        return similarities
    
    def _cosine_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Calculate cosine distance between two vectors
        
        Args:
            a: First vector
            b: Second vector
            
        Returns:
            Cosine distance (1 - cosine similarity)
        """
        return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def _report_test_image_results(self, test_filename: str, similarities: List[Dict[str, Any]]):
        """
        Add test image results to the report
        
        Args:
            test_filename: Filename of the test image
            similarities: List of similarity scores with reference images
        """
        # Calculate overall similarity score using different methods
        overall_score_product = self._calculate_overall_similarity_product(similarities)
        overall_score_top5 = self._calculate_overall_similarity_top_n(similarities, n=5)
        overall_score_geo_mean = self._calculate_overall_similarity_geo_mean(similarities)
        
        report_content = f"\n### Test Image: {test_filename}\n\n"
        report_content += f"![Test Image](./images/test/{test_filename})\n\n"
        report_content += f"**Overall Similarity Scores:**\n"
        report_content += f"- Product of all similarities: {overall_score_product:.6f}\n"
        report_content += f"- Product of top 5 similarities: {overall_score_top5:.6f}\n"
        report_content += f"- Geometric mean of similarities: {overall_score_geo_mean:.6f}\n\n"
        report_content += "#### Top 5 Similar Reference Images\n\n"
        report_content += "| Rank | Reference Image | Filename | Similarity Score |\n"
        report_content += "|------|----------------|----------|------------------|\n"
        
        # Add top 5 similar images
        for i, sim in enumerate(similarities[:5]):
            ref_img = sim["reference_image"]
            ref_filename = ref_img.filename
            score = sim["similarity"] * 100  # Convert to percentage
            report_content += f"| {i+1} | ![Ref {i+1}](./images/reference/{ref_filename}) | {ref_filename} | {score:.2f}% |\n"
        
        # Create similarity distribution plot
        self._create_similarity_histogram(test_filename, similarities)
        report_content += f"\n#### Similarity Distribution\n\n"
        report_content += f"![Similarity Histogram](./images/{test_filename}_similarity_hist.png)\n\n"
        report_content += "---\n"
        
        self._append_to_report(report_content)
        
        # Also save detailed similarity data as JSON
        with open(os.path.join(self.report_dir, f"{test_filename}_similarity.json"), 'w') as f:
            json_data = {
                "test_image": test_filename,
                "overall_similarity_product": overall_score_product,
                "overall_similarity_top5": overall_score_top5,
                "overall_similarity_geo_mean": overall_score_geo_mean,
                "similarities": [
                    {
                        "reference_filename": s["filename"],
                        "similarity": s["similarity"]
                    } for s in similarities
                ]
            }
            json.dump(json_data, f, indent=2)
    
    def _calculate_overall_similarity_product(self, similarities: List[Dict[str, Any]]) -> float:
        """Calculate overall similarity as product of all individual similarities"""
        scores = [s["similarity"] for s in similarities]
        return np.prod(scores) if scores else 0.0
    
    def _calculate_overall_similarity_top_n(self, similarities: List[Dict[str, Any]], n: int = 5) -> float:
        """Calculate overall similarity as product of top N individual similarities"""
        scores = [s["similarity"] for s in similarities[:n]]
        return np.prod(scores) if scores else 0.0
    
    def _calculate_overall_similarity_geo_mean(self, similarities: List[Dict[str, Any]]) -> float:
        """Calculate overall similarity as geometric mean of all individual similarities"""
        scores = [s["similarity"] for s in similarities]
        if not scores:
            return 0.0
        # Geometric mean: nth root of the product of n numbers
        return np.exp(np.mean(np.log(scores))) if all(s > 0 for s in scores) else 0.0
    
    def _create_similarity_histogram(self, test_filename: str, similarities: List[Dict[str, Any]]):
        """
        Create and save a histogram of similarity scores
        
        Args:
            test_filename: Filename of the test image
            similarities: List of similarity scores
        """
        scores = [s["similarity"] for s in similarities]
        
        plt.figure(figsize=(10, 6))
        plt.hist(scores, bins=20, alpha=0.7)
        plt.xlabel('Similarity Score')
        plt.ylabel('Number of Images')
        plt.title(f'Similarity Distribution for {test_filename}')
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        avg = np.mean(scores)
        median = np.median(scores)
        plt.axvline(x=avg, color='r', linestyle='--', label=f'Mean: {avg:.3f}')
        plt.axvline(x=median, color='g', linestyle='--', label=f'Median: {median:.3f}')
        plt.legend()
        
        # Save the plot
        plt.savefig(os.path.join(self.report_dir, f"images/{test_filename}_similarity_hist.png"))
        plt.close()
    
    def create_summary(self):
        """Create a summary of the similarity test at the end of the report"""
        summary = "\n## Summary\n\n"
        summary += "This report documents the performance of CLIP embeddings for image similarity search.\n\n"
        summary += "### Overall Similarity Score Methods\n\n"
        summary += "For each test image, three overall similarity scores are calculated:\n\n"
        summary += "1. **Product of all similarities**: Multiplies all similarity scores together\n"
        summary += "2. **Product of top 5 similarities**: Multiplies only the top 5 similarity scores\n"
        summary += "3. **Geometric mean of similarities**: Takes the nth root of the product of n similarity scores\n\n"
        summary += "The geometric mean typically provides the most balanced measure across different numbers of reference images.\n\n"
        summary += "### Key Observations:\n\n"
        summary += "1. The similarity scores show how well CLIP can identify visually similar images\n"
        summary += "2. Higher scores (closer to 100%) indicate greater visual similarity\n"
        summary += "3. The distribution plots show the range of similarity scores across all reference images\n\n"
        
        summary += "### How to Interpret Results:\n\n"
        summary += "- **High similarity with correct matches**: CLIP is working well for your use case\n"
        summary += "- **Low similarity with expected matches**: CLIP may not be capturing the features you care about\n"
        summary += "- **Unexpected high matches**: Examine what visual features CLIP is focusing on\n\n"
        
        summary += "### Next Steps:\n\n"
        summary += "- Fine-tune similarity thresholds based on these results\n"
        summary += "- Consider adjusting the CLIP model or parameters if needed\n"
        summary += "- Test with more diverse images to validate performance across different scenarios\n"
        
        self._append_to_report(summary)
        
    def run(self, test_images_dir: str):
        """
        Run the full similarity testing process
        
        Args:
            test_images_dir: Directory containing test images
        """
        # Setup directories and reference album
        self.setup(test_images_dir)
        
        # Process test images
        self.process_test_images()
        
        # Create summary
        self.create_summary()
        
        print(f"\nSimilarity test complete! Report saved to: {self.report_file}")


def main():
    """Main entry point for the script"""
    parser = argparse.ArgumentParser(description="Test CLIP image similarity between test images and 'My Photos' album")
    parser.add_argument("--test-dir", "-t", help="Directory containing test images", default='downloaded_photos')
    
    args = parser.parse_args()
    
    # Run similarity test
    tester = SimilarityTester()
    tester.run(args.test_dir)


if __name__ == "__main__":
    main()