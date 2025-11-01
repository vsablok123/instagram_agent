#!/usr/bin/env python3
"""
Instagram Agent

This application selects the best photos from an album based on a user prompt,
using AI to find and curate photos for Instagram posts.
"""

import os
import json
import shutil
import argparse
from typing import List, Dict, Any, Optional
import re

# Import components from existing modules
from vectorstore import vector_store
from gpicker import download_media_items
from llm_inference import call_openai, image_selector, extract_json_from_response
from database import get_db, Album, get_album_image_descriptions
from model import MediaItem

# Load prompts from the prompts.json file
with open("prompts.json", 'r') as f:
    PROMPTS = json.load(f)

def analyze_prompt(user_prompt: str) -> Dict[str, Any]:
    """
    Analyze the user prompt and break it down into sub_prompts for image selection.
    
    Args:
        user_prompt: The user's overall prompt for photo selection
        
    Returns:
        Dict containing sub_prompts, num_photos to select, and num_shortlist per prompt
    """
    print(f"Analyzing user prompt: '{user_prompt}'")
    
    try:
        # Call OpenAI to analyze the prompt
        system_prompt = PROMPTS["prompt_analyzer_system"]
        result = call_openai(
            system_prompt=system_prompt,
            model_prompt=user_prompt,
            max_tokens=500
        )
        
        # Parse the JSON response
        response_data = extract_json_from_response(result)
        
        # Ensure we have at least one sub_prompt
        if not response_data:
            response_data = [{"sub_prompt": user_prompt, "num_photos": 8, "num_shortlist_photos": 40}]
        
        # Log the analysis results
        print(f"Analyzed user prompt into {len(response_data)} sub_prompts")
        for i, sub_response in enumerate(response_data):
            print(f"sub_prompt {i+1}: {sub_response['sub_prompt']}")
            print(f"Total photos to select: {sub_response['num_photos']}")
            print(f"Number to shortlist per prompt: {sub_response['num_shortlist_photos']}")

        return response_data
    except Exception as e:
        print(f"Error analyzing prompt: {e}")
        # Fallback to using the original prompt
        return [{
            "sub_prompt": [user_prompt],
            "num_photos": 8,
            "num_shortlist": 40
        }]

def analyze_prompt_with_context(user_prompt: str, album_id: str) -> Dict[str, Any]:
    """
    Analyze the user prompt with context from image descriptions in the album
    to create more relevant sub_prompts for image selection.
    
    Args:
        user_prompt: The user's overall prompt for photo selection
        album_id: The ID of the album being analyzed
        
    Returns:
        Dict containing sub_prompts, num_photos to select, and num_shortlist per prompt
    """
    print(f"Analyzing user prompt with album context: '{user_prompt}'")
    
    try:
        # Get image descriptions from the album using the new database function
        context_texts = get_album_image_descriptions(album_id)
        
        # If we have no context texts, fall back to regular analyze_prompt
        if not context_texts:
            print("No image descriptions found in album, using standard prompt analysis.")
            return analyze_prompt(user_prompt)
        
        # Create a summary of the album context
        album_context = "\n".join(context_texts)  # Limit to first 30 descriptions
        print(f"Using {len(context_texts)} image descriptions as context")
        
        # Call OpenAI with the context-enhanced prompt
        instruction_prompt = PROMPTS["prompt_analyser_system_with_context"]
        context_prompt = f"""
I'm analyzing an album with the following image descriptions to understand its content:

{album_context}

Here is the user input about what kind of photos he is looking for within the album:
{user_prompt}

{instruction_prompt}
"""
        
        result = call_openai(
            system_prompt="You are an AI assistant that can create context-aware sub-prompts to be fed to an image selector, Expert at returning JSON outputs.",
            model_prompt=context_prompt,
            max_tokens=700
        )
        
        # Parse the JSON response
        response_data = extract_json_from_response(result)
        
        # Ensure we have at least one sub_prompt
        if not response_data:
            response_data = [{"sub_prompt": user_prompt, "num_photos": 8, "num_shortlist_photos": 40}]
        
        # Log the analysis results
        print(f"Analyzed user prompt into {len(response_data)} context-aware sub_prompts")
        for i, sub_response in enumerate(response_data):
            print(f"sub_prompt {i+1}: {sub_response['sub_prompt']}")
            print(f"Total photos to select: {sub_response['num_photos']}")
            print(f"Number to shortlist per prompt: {sub_response['num_shortlist_photos']}")

        return response_data
        
    except Exception as e:
        print(f"Error analyzing prompt with context: {e}")
        import traceback
        traceback.print_exc()
        # Fallback to regular analyze_prompt
        print("Falling back to standard prompt analysis without context")
        return analyze_prompt(user_prompt)

def get_album_info(album_name: str) -> Optional[Dict[str, Any]]:
    """
    Get information about an album from the database.
    
    Args:
        album_name: Name of the album to search for
        
    Returns:
        Dict with album information or None if not found
    """
    try:
        db = next(get_db())
        album = db.query(Album).filter(Album.title == album_name).first()
        
        if album:
            album_info = {
                "id": album.id,
                "title": album.title,
                "item_count": album.item_count
            }
            db.close()
            return album_info
        else:
            print(f"Album '{album_name}' not found in database.")
            db.close()
            return None
    except Exception as e:
        print(f"Error getting album info: {e}")
        return None

def search_and_shortlist(sub_prompt: str, album_id: str, limit: int = 20) -> List[MediaItem]:
    """
    Search for images in the database that match a sub_prompt.
    
    Args:
        sub_prompt: Specific prompt to search for
        album_id: ID of the album to search in
        limit: Maximum number of results to return
        
    Returns:
        List of MediaItem objects matching the prompt
    """
    try:
        print(f"Searching for images matching: '{sub_prompt}'")
        
        media_items = vector_store.search_similar_images(
            text_query=sub_prompt,
            album_id=album_id,
            limit=limit
        )
        print(f"Found {len(media_items)} matching images")
        return media_items
    except Exception as e:
        print(f"Error searching for images: {e}")
        return []

def search_and_shortlist_improved(sub_prompt: str, album_id: str, limit: int = 20) -> List[MediaItem]:
    """
    Search for images in the database that match a sub_prompt using both text and image embeddings.
    
    Args:
        sub_prompt: Specific prompt to search for
        album_id: ID of the album to search in
        limit: Maximum number of results to return
        
    Returns:
        List of MediaItem objects matching the prompt
    """
    try:
        print(f"Searching for images matching: '{sub_prompt}' using combined text and image search")
        
        media_items = vector_store.search_similar_images_by_text(
            text_query=sub_prompt,
            album_id=album_id,
            limit=limit,
            text_weight=0.4,  # Give more weight to text descriptions
            image_weight=0.6   # And less weight to image similarities
        )
        print(f"Found {len(media_items)} matching images")
        return media_items
    except Exception as e:
        print(f"Error searching for images with improved method: {e}")
        # Fallback to standard search
        print("Falling back to standard image search")
        return search_and_shortlist(sub_prompt, album_id, limit)

def process_sub_prompt(
    sub_prompt: str, 
    album_id: str, 
    shortlist_limit: int = 20,
    working_dir: str = "temp_shortlisted"
) -> Dict[str, Any]:
    """
    Process a single sub_prompt to find and download shortlisted images.
    
    Args:
        sub_prompt: The specific prompt to search for
        album_id: ID of the album to search in
        shortlist_limit: Maximum number of images to shortlist
        working_dir: Base directory for shortlisted images
        
    Returns:
        Dict containing the sub_prompt, media_items, and download_folder
    """
    # Create a sanitized folder name from the sub_prompt
    # Replace spaces and special chars with underscores
    folder_name = re.sub(r'[^a-zA-Z0-9]', '_', sub_prompt)
    folder_name = re.sub(r'_+', '_', folder_name)[:30]  # Limit length and collapse multiple underscores
    download_folder = os.path.join(working_dir, folder_name)
    
    # Search for matching images
    media_items = search_and_shortlist(sub_prompt, album_id, shortlist_limit)
    
    if not media_items:
        print(f"No images found for prompt: '{sub_prompt}'")
        return {
            "sub_prompt": sub_prompt,
            "media_items": [],
            "download_folder": download_folder,
            "downloaded_files": []
        }
    
    # Download the shortlisted images
    print(f"Downloading {len(media_items)} shortlisted images to {download_folder}")
    os.makedirs(download_folder, exist_ok=True)
    downloaded_files = download_media_items(media_items, download_folder)
    
    return {
        "sub_prompt": sub_prompt,
        "media_items": media_items,
        "download_folder": download_folder,
        "downloaded_files": downloaded_files
    }

def select_final_images(shortlisted_results: List[Dict], user_prompt: str, num_photos: int) -> List[MediaItem]:
    """
    Select the final images from shortlisted results using AI.
    
    Args:
        shortlisted_results: List of dictionaries containing shortlisted results
        user_prompt: Original user prompt
        num_photos: Number of photos to select in total
        
    Returns:
        List of selected MediaItem objects
    """
    final_selected_images = {}
    
    # Process each sub_prompt's results
    for result in shortlisted_results:
        sub_prompt = result["sub_prompt"]
        media_items = result["media_items"]
        download_folder = result["download_folder"]
        
        if not media_items:
            continue
        
        # Prepare paths for the image_selector function
        shortlisted_image_paths = {}
        for item in media_items:
            image_path = os.path.join(download_folder, item.filename)
            if os.path.exists(image_path):
                shortlisted_image_paths[image_path] = item
        
        if not shortlisted_image_paths:
            continue
        
        # Calculate how many images to select from this sub_prompt
        # For simplicity, distribute evenly among sub_prompts with at least one valid result
        photos_per_prompt = max(1, num_photos // len(shortlisted_results))
        
        # Use the image_selector to choose the best images
        print(f"Selecting best images for: '{sub_prompt}'")
        selected = image_selector(
            user_prompt=f"{sub_prompt}. Select {photos_per_prompt} best images.",
            # shortlisted_images=media_items,
            shortlisted_image_paths=shortlisted_image_paths
        )
        
        if selected:
            final_selected_images[download_folder] = selected
            print(f"Selected {len(selected)} images from '{sub_prompt}'")
    
    # If we have more than num_photos, trim to the requested number
    # if len(final_selected_images) > num_photos:
    #     final_selected_images = final_selected_images[:num_photos]
    
    return final_selected_images

def create_instagram_album(selected_images: List[MediaItem], album_name: str) -> List[str]:
    """
    Create an Instagram album with the selected images.
    
    Args:
        selected_images: List of MediaItem objects for the final selection
        album_name: Name of the original album
        
    Returns:
        List of paths to the copied images
    """
    # Create the Instagram album folder
    instagram_folder = f"instagram_album_{album_name}"
    instagram_folder = re.sub(r'[^a-zA-Z0-9_]', '_', instagram_folder)
    #delete the folder if it exists
    if os.path.exists(instagram_folder):
        shutil.rmtree(instagram_folder)
    # Create the folder
    os.makedirs(instagram_folder, exist_ok=True)
        
    download_media_items(selected_images, 
                         destination_folder=instagram_folder, 
                         original_quality=True)
    
    print(f"\nCreated Instagram album '{instagram_folder}' with {len(selected_images)} photos")

def cleanup_temp_files():
    """Clean up temporary files and folders"""
    try:
        if os.path.exists("temp_shortlisted"):
            shutil.rmtree("temp_shortlisted")
            print("Cleaned up temporary files")
    except Exception as e:
        print(f"Error cleaning up temporary files: {e}")

def save_my_best_photos():
    """
    Find and save the best photos for your profile by comparing with a target album.
    
    Args:
        target_album_name: Name of the album to compare against
        max_profile_photos: Maximum number of photos to select (default: 6)
        batch_size: Maximum number of photos to process in each batch (default: 10)
        
    Returns:
        List of paths to the saved profile photos
    """
    """Main entry point for the Instagram Agent"""
    parser = argparse.ArgumentParser(description="Instagram Agent - Select the best photos for Instagram")
    parser.add_argument("--album", "-a", help="Name of the album to select photos from", default="Goa Trip OG")
    parser.add_argument("--num-photos", "-n", type=int, help="Number of photos to select (default: 8)", default=10)
    parser.add_argument("--keep-temp", "-k", action="store_true", help="Keep temporary files", default=False)
    
    args = parser.parse_args()
    max_profile_photos = args.num_photos
    batch_size = 10
    print(f"\n=== Finding Best Profile Photos Based On Album: {args.album} ===")

    # Step 1: Get album information for "My Photos" and target album
    reference_album_info = get_album_info("My Photos")
    target_album_info = get_album_info(args.album)
    
    if not reference_album_info:
        print("Error: 'My Photos' album not found. Please import your photos first.")
        return []
        
    if not target_album_info:
        print(f"Error: Target album '{args.album}' not found.")
        return []
    
    print(f"Found 'My Photos' album (ID: {reference_album_info['id']}) with {reference_album_info['item_count']} photos")
    print(f"Found target album '{args.album}' (ID: {target_album_info['id']}) with {target_album_info['item_count']} photos")
    
    # Step 2: Search for similar images between albums
    print("\nSearching for similar photos between albums...")
    similar_photos = vector_store.search_similar_images_by_image(
        reference_album_id=reference_album_info["id"],
        target_album_id=target_album_info["id"]
    )
    
    if not similar_photos:
        print("No similar photos found between the albums.")
        return []
        
    print(f"Found {len(similar_photos)} similar photos")
    
    # Create a temporary folder for downloaded similar photos
    temp_folder = "temp_profile_photos"
    os.makedirs(temp_folder, exist_ok=True)
    
    # Step 3: Download similar photos
    print(f"\nDownloading photos to {temp_folder}...")
    downloaded_paths = download_media_items(similar_photos, temp_folder)
    
    if not downloaded_paths:
        print("Failed to download any photos.")
        shutil.rmtree(temp_folder, ignore_errors=True)
        return []
        
    # Step 4: Create a mapping between file paths and media items
    path_to_media_item = {}
    for path in downloaded_paths:
        filename = os.path.basename(path)
        for item in similar_photos:
            if item.filename == filename:
                path_to_media_item[path] = item
                break
    
    # Step 5: Process photos in batches through image selector
    selected_photos = []
    
    # Calculate how many images to select from each batch
    num_batches = (len(downloaded_paths) + batch_size - 1) // batch_size
    photos_per_batch = max(1, max_profile_photos // num_batches) if num_batches > 0 else 0
    remaining_selections = max_profile_photos
    
    print(f"\nSelecting best profile photos (up to {max_profile_photos})...")
    
    # Create batches
    batches = []
    for i in range(0, len(downloaded_paths), batch_size):
        batches.append(downloaded_paths[i:i+batch_size])
    
    # Process each batch
    for i, batch in enumerate(batches):
        # Adjust the number of photos to select from this batch
        if i == len(batches) - 1:
            # Last batch gets all remaining selections
            photos_to_select = remaining_selections
        else:
            photos_to_select = min(photos_per_batch, remaining_selections)
            
        if photos_to_select <= 0:
            break
            
        print(f"\nBatch {i+1}/{len(batches)}: Selecting {photos_to_select} best photos from {len(batch)} candidates")
        
        # Create a prompt for the image selector
        batch_prompt = f"[Profile Photos] Select {photos_to_select} best photos for my Instagram profile. Choose photos that show me clearly, with good composition, lighting, and that present me in the most positive and fun way."
        
        # Create a dictionary of paths to MediaItems for this batch
        batch_paths_to_items = {path: path_to_media_item.get(path) for path in batch if path in path_to_media_item}
        
        # Select best photos from this batch
        batch_selected = image_selector(
            user_prompt=batch_prompt,
            shortlisted_image_paths=batch_paths_to_items
        )
        
        if batch_selected:
            selected_photos.extend(batch_selected)
            remaining_selections -= len(batch_selected)
            print(f"Selected {len(batch_selected)} photos from batch {i+1}")

    # Step 5: Create the Instagram album
    create_instagram_album(
        selected_images=selected_photos,
        album_name="Vighnesh" + args.album
    )
    
    # Step 8: Clean up temporary files
    try:
        shutil.rmtree(temp_folder)
        print("\nCleaned up temporary files")
    except Exception as e:
        print(f"Warning: Could not remove temporary folder: {e}")
    
    print(f"\nCreated profile album '{args.album}' with {len(selected_photos)} photos")

def main():
    """Main entry point for the Instagram Agent"""
    parser = argparse.ArgumentParser(description="Instagram Agent - Select the best photos for Instagram")
    parser.add_argument("--album", "-a", help="Name of the album to select photos from", default="Goa Trip OG")
    parser.add_argument("--prompt", "-p", help="Prompt describing what kind of photos to select", default="I went to Goa with two of my friends.I want great photos with all three people in the frame. ALL THREE. ")
    parser.add_argument("--num-photos", "-n", type=int, help="Number of photos to select (default: 8)", default=12)
    parser.add_argument("--keep-temp", "-k", action="store_true", help="Keep temporary files", default=False)
    parser.add_argument("--use-context", "-c", action="store_true", help="Use image context for better prompts", default=True)
    parser.add_argument("--use-text-search", "-t", action="store_true", help="Use combined text and image search", default=True)
    
    args = parser.parse_args()
    
    # Create a unique folder for this run based on album name
    run_folder = f"instagram_agent_run_{re.sub(r'[^a-zA-Z0-9]', '_', args.album)}"
    
    # If the folder exists, remove it to start fresh
    if os.path.exists(run_folder):
        shutil.rmtree(run_folder)
    
    # Create the run folder and temp directory for shortlisted photos
    os.makedirs(run_folder, exist_ok=True)
    os.makedirs("temp_shortlisted", exist_ok=True)
    
    try:
        # Step 1: Get album information
        album_info = get_album_info(args.album)
        if not album_info:
            print(f"Error: Album '{args.album}' not found.")
            return
        
        # Save album info
        with open(os.path.join(run_folder, "01_album_info.json"), 'w') as f:
            json.dump(album_info, f, indent=2)
        
        print(f"\n=== Instagram Agent ===")
        print(f"Album: {args.album} (ID: {album_info['id']})")
        print(f"Prompt: {args.prompt}")
        print(f"Number of photos to select: {args.num_photos}")
        print(f"Using context-aware prompts: {args.use_context}")
        print(f"Using text-based search: {args.use_text_search}")
        print(f"Saving results to: {run_folder}")
        
        # Step 2: Analyze the user prompt to get sub_prompts
        # Use context-aware prompt analysis if requested
        if args.use_context:
            sub_prompts_data = analyze_prompt_with_context(args.prompt, album_info["id"])
        else:
            sub_prompts_data = analyze_prompt(args.prompt)
        
        # Save prompt analysis
        with open(os.path.join(run_folder, "02_prompt_analysis.json"), 'w') as f:
            json.dump(sub_prompts_data, f, indent=2)
        
        # Step 3: Process each sub_prompt to get shortlisted images
        shortlisted_results = []
        for i, sub_prompt in enumerate(sub_prompts_data):
            # Choose the search function based on user preference
            if args.use_text_search:
                # Use the new combined text and image search
                print(f"\nProcessing sub_prompt {i+1} with combined text and image search...")
                media_items = search_and_shortlist_improved(
                    sub_prompt=sub_prompt['sub_prompt'],
                    album_id=album_info["id"],
                    limit=sub_prompt.get("num_shortlist_photos", 20)
                )
            else:
                # Use the standard image search
                print(f"\nProcessing sub_prompt {i+1} with standard image search...")
                media_items = search_and_shortlist(
                    sub_prompt=sub_prompt['sub_prompt'],
                    album_id=album_info["id"],
                    limit=sub_prompt.get("num_shortlist_photos", 20)
                )
                
            # Create a sanitized folder name from the sub_prompt
            folder_name = re.sub(r'[^a-zA-Z0-9]', '_', sub_prompt['sub_prompt'])
            folder_name = re.sub(r'_+', '_', folder_name)[:30]
            download_folder = os.path.join("temp_shortlisted", folder_name)
            os.makedirs(download_folder, exist_ok=True)
            
            # Download the shortlisted images
            downloaded_files = []
            if media_items:
                print(f"Downloading {len(media_items)} shortlisted images to {download_folder}")
                downloaded_files = download_media_items(media_items, download_folder)
            
            result = {
                "sub_prompt": sub_prompt['sub_prompt'],
                "media_items": media_items,
                "download_folder": download_folder,
                "downloaded_files": downloaded_files
            }
            shortlisted_results.append(result)
            
            # Save shortlist result (excluding the actual media items for brevity)
            save_result = {
                "sub_prompt": result["sub_prompt"],
                "download_folder": result["download_folder"],
                "downloaded_files": result["downloaded_files"],
                "media_item_count": len(result["media_items"])
            }
            with open(os.path.join(run_folder, f"03_shortlist_{i+1}.json"), 'w') as f:
                json.dump(save_result, f, indent=2)
        
        # Filter out results with no media items
        shortlisted_results = [r for r in shortlisted_results if r["media_items"]]
        
        if not shortlisted_results:
            print("No matching images found for any sub_prompt.")
            return
        
        # Step 4: Select the final images from the shortlisted ones
        final_selected_images = select_final_images(
            shortlisted_results=shortlisted_results,
            user_prompt=args.prompt,
            num_photos=args.num_photos
        )
        #save the details of final selected images in run folder
        final_images_save_result = [
            {"id": item.id,
             "filename": item.filename,
             "base_url": item.base_url,
             "collection_name": collection_name,}
             for collection_name, collection in final_selected_images.items()
             for item in collection
        ]
        with open(os.path.join(run_folder, f"04_final_list.json"), 'w') as f:
            json.dump(final_images_save_result, f, indent=2)

        final_selected_images = [
            item for collection in final_selected_images.values() for item in collection]
        if not final_selected_images:
            print("No final images were selected.")
            if not args.keep_temp:
                cleanup_temp_files()
            return
        
        print(f"\nSelected {len(final_selected_images)} final images")
        
        # Step 5: Create the Instagram album
        create_instagram_album(
            selected_images=final_selected_images,
            album_name=args.album
        )
        
        # Step 6: Cleanup
        if not args.keep_temp:
            cleanup_temp_files()
            
        print("\nDone! Ready for Instagram posting!")
        
    except Exception as e:
        print(f"Error running Instagram Agent: {e}")
        import traceback
        traceback.print_exc()
        
        # Still cleanup on error unless keep_temp is specified
        if not args.keep_temp:
            cleanup_temp_files()

if __name__ == "__main__":
    main()
    # save_my_best_photos()