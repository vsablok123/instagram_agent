import json
import os
from gpicker import download_media_items

def test_sample_download():
    """Test downloading a sample media item from the sample_objects.json file"""
    print("=== TESTING GOOGLE PHOTOS DOWNLOAD ===\n")
    
    # Load the sample media item
    try:
        with open('sample_objects.json', 'r') as f:
            sample_data = json.load(f)
            
        # Create a list with just this media item to test download
        media_items = [sample_data]
        
        # Create a test download folder
        test_folder = 'test_download'
        if not os.path.exists(test_folder):
            os.makedirs(test_folder)
            
        print(f"Attempting to download media item: {sample_data.get('mediaFile', {}).get('filename', 'Unknown')}")
        print(f"Using baseUrl: {sample_data.get('mediaFile', {}).get('baseUrl')}\n")
        
        # Call the download function with our clean implementation
        downloaded_files = download_media_items(media_items, test_folder)
        
        if downloaded_files:
            print(f"\nSUCCESS! Downloaded {len(downloaded_files)} files:")
            for file in downloaded_files:
                file_size = os.path.getsize(file)
                print(f" - {file} ({file_size/1024:.1f} KB)")
            return True
        else:
            print("\nFAILED: No files were downloaded.")
            return False
            
    except Exception as e:
        print(f"Error during test: {e}")
        return False

if __name__ == "__main__":
    test_sample_download()