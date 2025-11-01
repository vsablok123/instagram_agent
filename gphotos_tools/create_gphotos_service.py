from gphotos_tools.google_apis import create_service

client_secret_file = "service_account.json"


def create_picker_service():
    """Create a Google Photos Picker API service instance"""
    client_secret_file = "service_account.json"
    # The Picker API uses photospicker as the API name
    API_NAME = "photospicker"
    API_VERSION = "v1"
    # Updated scope for Picker API
    SCOPES = ["https://www.googleapis.com/auth/photospicker.mediaitems.readonly"]
    
    picker_service = create_service(client_secret_file, API_NAME, API_VERSION, SCOPES)
    return picker_service

picker_service = create_picker_service()