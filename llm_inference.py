import os
import json
import base64
from openai import OpenAI
from model import MediaItem
import re

client = OpenAI(api_key="ADD-KEY-HERE")
vighnesh_image_dir = "images/my_images"

with open("prompts.json", 'r') as data:
    prompts = json.load(data)

def extract_json_from_response(response_text):
    """
    Extract JSON from a response string that might be wrapped in markdown code blocks or contain
    other formatting elements. Handles various formats of JSON output from OpenAI.
    
    Args:
        response_text: The response text from OpenAI that contains JSON
        
    Returns:
        Parsed JSON object or None if parsing fails
    """
    if not response_text:
        print("Empty response text")
        return None
    
    try:
        # First try: Direct JSON parsing of the entire response
        return json.loads(response_text)
    except json.JSONDecodeError:
        # Second try: Extract JSON from markdown code block
        try:
            # Match ```json ... ``` pattern
            code_block_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response_text)
            if code_block_match:
                json_str = code_block_match.group(1)
                return json.loads(json_str)
            
            # Third try: Find anything that looks like JSON object or array
            json_pattern_match = re.search(r'(\[|\{)[\s\S]*?(\]|\})', response_text)
            if json_pattern_match:
                json_str = json_pattern_match.group(0)
                return json.loads(json_str)
        except (json.JSONDecodeError, re.error) as e:
            print(f"Error extracting JSON from response: {e}")
    
    print("Failed to extract valid JSON from response")
    return None

def call_openai(model="gpt-4o",
                system_prompt = "You are a helpful assistant.",
                model_prompt = "",
                max_tokens=100):
    try:
        response = client.responses.create(
            model=model,
            input=[
                {"role": "developer", "content": system_prompt},
                {
                    "role": "user",
                    "content": model_prompt
                }
            ],
            max_output_tokens=max_tokens
        )
        return response.output_text
    except Exception as e:
        print(f"An error occurred: {e}")
        return None

def generate_image_summary(image_path):
    """
    Generate a concise 1-2 line summary of an image using GPT-4o
    
    Args:
        image_path: Path to the image file
        
    Returns:
        String containing the concise text summary
    """
    try:
        # Function to encode the image
        def encode_image(image_path):
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        
        # Encode image to base64
        base64_image = encode_image(image_path)
        
        # Create image content for OpenAI
        image_content = [{
            "type": "input_image", 
            "image_url": f"data:image/jpeg;base64,{base64_image}"
        }]
        
        # Add text instruction
        content = [{"type": "input_text", 
                    "text": prompts["image_summary_prompt"]}]
        content.extend(image_content)
        
        # Call OpenAI with the image
        system_prompt = "You are a concise image description assistant. Provide brief and accurate summaries of images"
        summary = call_openai(
            system_prompt=system_prompt,
            model_prompt=content,
            max_tokens=150  # Limiting to ensure concise responses
        )
        
        return summary.strip() if summary else "No description available."
        
    except Exception as e:
        print(f"Error generating image summary: {e}")
        return "Error generating image description."

def image_selector(user_prompt=None,
                    shortlisted_images: list[MediaItem] = None,
                    shortlisted_image_paths : dict = None):
    # Function to encode the image
    def encode_image(image_path):
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    if shortlisted_images is None:
        if type(shortlisted_image_paths) == dict:
            image_paths = list(shortlisted_image_paths.keys())
        elif type(shortlisted_image_paths) == list:
            image_paths = shortlisted_image_paths
        else:
            raise Exception("Image paths data type is not recognized, please check inputs.")
    else:
        image_paths = []
        for item in shortlisted_images:
            image_name = item.filename
            image_paths.append(f"result_photos/{image_name}")
    
    try:
        system_prompt = prompts["system_prompt"]

        # Create content with image positions for the user prompt
        position_context = "\n\nImages are numbered from 0 to " + str(len(image_paths)-1) + ". Refer to images by their position number."
        
        openai_image_content = []

        model_prompt = prompts["general_user_prompt"]
        if user_prompt.startswith("[Profile Photos]"):
            model_prompt = prompts["my_photos_prompt"]
            #Add Vighnesh's images from directory to the context
            vighnesh_image_paths = [os.path.join(vighnesh_image_dir, f) for f in os.listdir(vighnesh_image_dir)]
            image_paths = vighnesh_image_paths + image_paths

        for i, image_path in enumerate(image_paths):
            base64_image = encode_image(image_path)
            oai_image_item = {
                "type": "input_image",
                "image_url": f"data:image/jpeg;base64,{base64_image}"
            }
            openai_image_content.append(oai_image_item)
        
        openai_content = [{"type": "input_text",
                          "text": model_prompt + user_prompt + position_context}]
        openai_content.extend(openai_image_content)
        
        response = call_openai(system_prompt=system_prompt,
                               model_prompt=openai_content,
                               max_tokens=200)  # Increased token limit for complete response

        # Extract selected image positions from the response with robust error handling
        selected_positions = extract_selected_images(response)
        

        # If we only have paths, return the selected paths
        selected_images = [image_paths[pos] for pos in selected_positions if pos < len(image_paths)]
        
        if type(shortlisted_image_paths) == dict:
            selected_images = [shortlisted_image_paths[path] for path in selected_images if path in shortlisted_image_paths]
        # Format final response
        return selected_images
        
    except Exception as e:
        print(f"OpenAI selection error: {str(e)}")
        # Fallback to top images by similarity if OpenAI fails
        return []

def extract_selected_images(response_text):
    """
    Extract the selected image positions from the model response with robust error handling.
    Always returns a list of integers, even if the response is malformed.
    """
    if not response_text:
        print("Empty response from OpenAI")
        return []
    
    try:
        # First, try to parse the entire response as JSON
        data = json.loads(response_text)
        if isinstance(data, dict) and "selected_images" in data:
            return [int(pos) for pos in data["selected_images"] if isinstance(pos, (int, str)) and str(pos).isdigit()]
    except json.JSONDecodeError:
        pass
    
    # If the above fails, try to extract JSON from the text
    try:
        # Look for JSON-like pattern in the response
        json_match = re.search(r'\{.*"selected_images"\s*:\s*\[.*\].*\}', response_text)
        if json_match:
            data = json.loads(json_match.group(0))
            if "selected_images" in data:
                return [int(pos) for pos in data["selected_images"] if isinstance(pos, (int, str)) and str(pos).isdigit()]
    except (json.JSONDecodeError, re.error):
        pass
    
    # If all else fails, try to find any numbers in the response
    try:
        # Look for numbers in the response text
        numbers = re.findall(r'\d+', response_text)
        if numbers:
            return [int(num) for num in numbers if int(num) < 1000]  # Limit to reasonable indices
    except Exception:
        pass
    
    # Default to returning an empty list if no valid positions are found
    print("Could not extract valid image positions from response")
    return []

if __name__ == '__main__':
    user_prompt = "Give me 1 photo with nature"
    #GET a list of all files in the directory result_photos. write python code to do this. use os.listdir
    directory = "result_photos"
    files = os.listdir(directory)
    # save the image files along with their relative paths
    image_files = [os.path.join(directory, f) for f in files]
    
    selected_images = image_selector(user_prompt=user_prompt, shortlisted_image_paths=image_files)