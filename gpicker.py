import os
import time
import datetime
import webbrowser
import requests
from gphotos_tools.create_gphotos_service import picker_service as service
from model import MediaItem

def pick_photos(max_items=10, min_items=1)-> list[MediaItem]:
    """
    Use the Google Photos Picker API to let a user select photos from their library
    
    Args:
        max_items (int): Maximum number of photos/videos user can select
        min_items (int): Minimum number of photos/videos user must select
    
    Returns:
        list: List of MediaItem objects containing details about selected photos/videos
    """

    print(f"\n=== Google Photos Picker Demo v2 ===")
    print(f"This will let you select {min_items}-{max_items} photos from your Google Photos library")
    
    try:
        # Step 1: Create a new picker session
        session_body = {}
        
        response = service.sessions().create(body=session_body).execute()
        session_id = response.get('id')
        picker_uri = response.get('pickerUri')
        
        if not picker_uri:
            print("Error: Could not create picker session")
            return None
            
        print("\nOpening Google Photos selection screen...\n")
        print(f"Session ID: {session_id}")
        
        # Step 2: Open the picker URL in the browser for the user to select photos
        webbrowser.open(picker_uri)
        print(f"Please select {min_items}-{max_items} photos in the Google Photos app that just opened")
        
        # Step 3: Poll the session to check if user completed their selection
        print("\nWaiting for you to complete your selection...")
        
        media_items_set = False
        max_attempts = 120  # Maximum polling attempts (increased from 60)
        attempt = 0
        default_poll_interval = 5  # Default 5 seconds between polls (reduced from 10)
        
        # Get initial polling configuration
        session_info = service.sessions().get(sessionId=session_id).execute()
        polling_config = session_info.get('pollingConfig', {})
        poll_interval = polling_config.get('intervalMs', default_poll_interval * 1000) / 1000
        
        while not media_items_set and attempt < max_attempts:
            # Wait for the recommended polling interval (or default)
            time.sleep(poll_interval)
            attempt += 1
            
            # Check session status
            session_info = service.sessions().get(sessionId=session_id).execute()
            media_items_set = session_info.get('mediaItemsSet', False)
            
            if media_items_set:
                print("\nPhoto selection complete!")
                break
                
            # Update polling interval based on server recommendations
            polling_config = session_info.get('pollingConfig', {})
            if 'intervalMs' in polling_config:
                # Convert to seconds, ensure it's not too short or too long
                new_interval = polling_config['intervalMs'] / 1000
                poll_interval = max(1, min(new_interval, 15))  # Between 1-15 seconds
            
            print(f"Still waiting... (attempt {attempt}/{max_attempts}, next check in {poll_interval:.1f}s)")
        
        if not media_items_set:
            print("\nTimeout waiting for photo selection. Please try again.")
            return None
            
        # Step 4: Get the selected media items
        response = service.mediaItems().list(sessionId=session_id).execute()
        api_media_items = response.get('mediaItems', [])
        
        # Handle pagination if there are more results
        next_page_token = response.get('nextPageToken')
        while next_page_token:
            response = service.mediaItems().list(
                sessionId=session_id,
                pageToken=next_page_token
            ).execute()
            api_media_items.extend(response.get('mediaItems', []))
            next_page_token = response.get('nextPageToken')
            
        print(f"\nSuccessfully retrieved {len(api_media_items)} selected items")
        
        # Step 5: Clean up by deleting the session (optional but good practice)
        try:
            service.sessions().delete(sessionId=session_id).execute()
            print("Session closed successfully")
        except Exception as e:
            print(f"Note: Could not close session: {e}")
        
        # Convert API results to MediaItem objects
        media_items = [MediaItem.from_google_photos(item) for item in api_media_items]
        return media_items  # Return Media Item format
        
    except Exception as e:
        print(f"Error during photo picking process: {e}")
        return None

def print_media_item_details(media_items):
    """Print details about the selected media items"""
    if not media_items:
        print("No media items to display")
        return
    
    # Convert to MediaItem objects if they're not already
    items_to_display = []
    for item in media_items:
        if isinstance(item, dict):
            items_to_display.append(MediaItem.from_google_photos(item))
        else:
            items_to_display.append(item)
    
    print(f"\n=== {len(items_to_display)} Selected Media Items ===")
    for i, item in enumerate(items_to_display):
        print(f"\nItem {i+1}:")
        print(f"  File name: {item.filename}")
        print(f"  MIME Type: {item.mime_type}")
        if item.created_at:
            print(f"  Created: {item.created_at}")
        
        # Get the download URL
        if item.base_url:
            print(f"  Download URL available: Yes")
        else:
            print(f"  Download URL available: No")

def download_media_items(media_items, destination_folder='downloaded_photos', original_quality=False):
    """Download media items to the specified folder using proper OAuth 2.0 authorization"""
    if not media_items:
        print("No media items to download")
        return []
    
        
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)
        
    downloaded_files = []
    
    # Extract the current OAuth token from the service
    credentials = service._http.credentials
    if not credentials:
        print("Error: No credentials available")
        return []
    
    # Ensure we have a valid token by refreshing if necessary
    if not credentials.valid:
        print("Token expired, refreshing...")
        credentials.refresh(service._http.request)
    
    # Get fresh OAuth bearer token
    oauth_token = credentials.token
    print(f"Using OAuth token: {oauth_token[:10]}...{oauth_token[-5:]}")
    
    for item in media_items:
        base_url = item.base_url
        filename = item.filename
        mime_type = item.mime_type
            
        if not base_url:
            print(f"Error: No download URL for item")
            continue
            
        # Determine file extension based on mimeType
        if mime_type.startswith('image/'):
            extension = mime_type.split('/')[1]
            # Handle HEIC/HEIF as special cases
            if extension.lower() in ['heic', 'heif']:
                if 'heic' in filename.lower():
                    extension = 'heic'
                else:
                    extension = 'heif'
        elif mime_type.startswith('video/'):
            continue
        else:
            extension = 'jpg'  # Default to jpg
            
        # Ensure filename has the correct extension
        # if not filename.lower().endswith(f'.{extension}'):
        #     filename = f"{filename}.{extension}"
            
        file_path = os.path.join(destination_folder, filename)
        
        try:
            # Set up the required Authorization header with OAuth bearer token
            headers = {
                'Authorization': f'Bearer {oauth_token}',
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
                'Accept': 'image/*,*/*',
            }
            
            # For media items from Picker API, we need to directly access 
            # the baseUrl without additional parameters first
            print(f"Downloading {filename}...")
            if original_quality:
                response = requests.get(f"{base_url}=d", headers=headers)
            else:
                response = requests.get(f"{base_url}", headers=headers)
            
            # If direct access fails, try with common Google Photos parameters
            if response.status_code != 200:
                print(f"Direct access failed, trying with download parameter...")
                
                # Try with the =d parameter
                download_url = f"{base_url}=d"
                response = requests.get(download_url, headers=headers)
                
                # If that fails, try with size specification
                if response.status_code != 200:
                    print(f"Download parameter failed, trying with size specification...")
                    
                    # Get image dimensions if available
                    width = item.width or 0
                    height = item.height or 0
                    
                    # Use image dimensions or default to maximum quality
                    if width and height:
                        download_url = f"{base_url}=w{width}-h{height}"
                    else:
                        download_url = f"{base_url}=w10000-h10000"  # Request high resolution
                        
                    response = requests.get(download_url, headers=headers)
            
            # Check if we got a successful response
            if response.status_code == 200:
                with open(file_path, 'wb') as f:
                    f.write(response.content)
                
                file_size = os.path.getsize(file_path)
                print(f"Downloaded: {filename} ({file_size/1024:.1f} KB)")
                downloaded_files.append(file_path)
            else:
                print(f"Failed to download {filename}: HTTP {response.status_code}")
                print(f"Response: {response.text[:100] if response.text else 'No response text'}")
                
        except Exception as e:
            print(f"Error downloading file: {e}")
    
    return downloaded_files

def run_picker_demo(max_photos=5, should_download=False, custom_folder=None):
    """Run a complete demo of the picker API"""
    print("GOOGLE PHOTOS PICKER API DEMO V2\n")
    
    # Let the user select photos
    selected_media_items = pick_photos(max_items=max_photos, min_items=1)
    
    if selected_media_items:
        # Print details about the selected items
        print_media_item_details(selected_media_items)
        
        # Download photos if requested
        if should_download:
            download_folder = custom_folder or 'downloaded_photos'
            print(f"\nDownloading photos to {download_folder}/...")
            
            downloaded_files = download_media_items(selected_media_items, download_folder)
            
            if downloaded_files:
                print(f"\nDownload complete! {len(downloaded_files)} files saved to {download_folder}/")
            else:
                print("\nNo files were downloaded.")
        
        return selected_media_items
    else:
        print("No photos were selected or an error occurred.")
        return None

if __name__ == "__main__":
    # Parse command line arguments if needed
    import sys
    
    max_photos = 5  # Default max photos
    should_download = True
    custom_folder = None
    
    # Very simple argument parsing
    if len(sys.argv) > 1:
        for arg in sys.argv[1:]:
            if arg.startswith('--max='):
                try:
                    max_photos = int(arg.split('=')[1])
                except:
                    pass
            elif arg == '--download':
                should_download = True
            elif arg.startswith('--folder='):
                custom_folder = arg.split('=')[1]
    
    # Run the demo
    run_picker_demo(max_photos=max_photos, should_download=should_download, custom_folder=custom_folder)