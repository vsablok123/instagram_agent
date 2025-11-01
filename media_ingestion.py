#!/usr/bin/env python3
"""
Google Photos to Database Import Script

This script allows you to pick photos from Google Photos and import them into the database
with vector embeddings for similarity search.
"""

import os
import sys
import uuid
import argparse
import tempfile
from datetime import datetime
from typing import List, Dict, Any, Optional

from gpicker import pick_photos, download_media_items
from vectorstore import vector_store
from database import get_db, Album, Image as DBImage, create_tables, ensure_vector_extension
from model import MediaItem
from llm_inference import generate_image_summary

def create_or_get_album(album_name: str) -> Dict:
    """
    Get an existing album or create a new one with the given name
    
    Args:
        album_name: Name of the album to create or get
        
    Returns:
        Dict containing album information
    """
    db = next(get_db())
    
    # Check if album already exists
    album = db.query(Album).filter(Album.title == album_name).first()
    
    if album:
        print(f"Found existing album: '{album_name}' (ID: {album.id})")
    else:
        # Create new album
        album_id = str(uuid.uuid4())
        album = Album(id=album_id, title=album_name)
        db.add(album)
        db.commit()
        db.refresh(album)
        print(f"Created new album: '{album_name}' (ID: {album.id})")
    
    db.close()
    
    return {
        "id": album.id,
        "title": album.title,
        "item_count": album.item_count
    }

def import_photos_to_db(media_items: List[MediaItem], album_id: str, download_folder: str) -> List[str]:
    """
    Import downloaded photos to the database with embeddings
    
    Args:
        media_items: List of media items from Google Photos
        album_id: ID of the album to import to
        download_folder: Folder where the photos were downloaded
        
    Returns:
        List of IDs of imported images
    """
        
    db = next(get_db())
    imported_ids = []
    
    # Get mapping of filenames to downloaded paths
    downloaded_files = {}
    for filename in os.listdir(download_folder):
        file_path = os.path.join(download_folder, filename)
        if os.path.isfile(file_path):
            downloaded_files[filename] = file_path
    
    # Process each media item
    for media_item in media_items:
        try:
            
            # Find downloaded file
            file_path = downloaded_files.get(media_item.filename)
            if not file_path:
                # Try to find by partial match (sometimes filename might have extra extensions)
                for dl_filename, dl_path in downloaded_files.items():
                    if media_item.filename in dl_filename or dl_filename in media_item.filename:
                        file_path = dl_path
                        break
            
            if not file_path:
                print(f"Warning: File not found for {media_item.filename}, skipping...")
                continue
                
            # Generate embedding for the image
            image_embedding = vector_store.process_image(file_path)
            if image_embedding is None:
                print(f"Warning: Could not generate image embedding for {media_item.filename}, skipping...")
                continue
            
            # Generate text summary for the image using GPT-4o
            print(f"Generating text summary for {media_item.filename}...")
            text_summary = generate_image_summary(file_path)
            print(f"Summary: {text_summary[:50]}...")
            
            # Create text embedding if summary is available
            text_embedding = None
            if text_summary and text_summary != "No description available." and text_summary != "Error generating image description.":
                text_embedding = vector_store.embed_text(text_summary)
                if text_embedding is None:
                    print(f"Warning: Could not generate text embedding for {media_item.filename}, proceeding with image embedding only...")
            
            # Update MediaItem with local path, embeddings, and text summary
            media_item.embedding = image_embedding.tolist()
            media_item.album_id = album_id
            media_item.id = str(uuid.uuid4())  # Generate a new ID for database
            
            # Convert MediaItem to database model and add the text summary and text embedding
            db_image_data = media_item.to_db_image()
            db_image_data['description'] = text_summary
            if text_embedding is not None:
                db_image_data['description_embedding'] = text_embedding.tolist()
            
            db_image = DBImage(**db_image_data)
            
            db.add(db_image)
            imported_ids.append(media_item.id)
            print(f"Imported: {media_item.filename}")
            
        except Exception as e:
            print(f"Error importing {media_item.filename}: {e}")
            import traceback
            traceback.print_exc()
    
    # Update album item count
    album = db.query(Album).filter(Album.id == album_id).first()
    if album:
        album.item_count += len(imported_ids)
    
    db.commit()
    db.close()
    
    return imported_ids

def main():
    """Main entry point for the script"""
    parser = argparse.ArgumentParser(description="Import photos from Google Photos to the database")
    parser.add_argument("--album-name", "-a", help="Name of the album to create or use", default="Goa Trip OG")
    parser.add_argument("--max-images", "-m", type=int, default=500, 
                        help="Maximum number of images to import (default: 10)")
    parser.add_argument("--download-folder", "-d", default="downloaded_photos",
                        help="Folder to download photos to (default: downloaded_photos)")
    
    args = parser.parse_args()
    
    # Ensure database tables exist
    ensure_vector_extension()
    create_tables()
    
    # Create or get the album
    album_info = create_or_get_album(args.album_name)
    
    print(f"\n=== Importing photos to album: {args.album_name} ===")
    print(f"Maximum images allowed: {args.max_images}")
    
    # Pick photos from Google Photos
    print("\nOpening Google Photos picker...")
    selected_media_items = pick_photos(max_items=args.max_images, min_items=1)
    
    if not selected_media_items:
        print("No photos were selected or an error occurred.")
        return
    
    print(f"\nSelected {len(selected_media_items)} photos from Google Photos")
    
    # Create download folder
    os.makedirs(args.download_folder, exist_ok=True)
    
    # Download selected photos
    print(f"\nDownloading photos to {args.download_folder}/...")
    downloaded_files = download_media_items(selected_media_items, args.download_folder)
    
    if not downloaded_files:
        print("No files were downloaded.")
        return
    
    print(f"\nDownloaded {len(downloaded_files)} files")
    
    # Import photos to database
    print("\nProcessing and importing photos to database...")
    imported_ids = import_photos_to_db(selected_media_items, album_info["id"], args.download_folder)
    
    # Summary
    print("\n=== Import Summary ===")
    print(f"Album: {args.album_name} (ID: {album_info['id']})")
    print(f"Photos selected: {len(selected_media_items)}")
    print(f"Photos downloaded: {len(downloaded_files)}")
    print(f"Photos imported: {len(imported_ids)}")
    
    print("\nImport complete!")

    #Delete the download_folder once the db import is completed
    if os.path.exists(args.download_folder):
        try:
            import shutil
            shutil.rmtree(args.download_folder)
        except Exception as e:
            print(f"Warning: Could not remove download folder: {e}")
    

if __name__ == "__main__":
    main()