import numpy as np
import json
from langchain_experimental.open_clip import OpenCLIPEmbeddings
from PIL import Image
import io
import requests
import os
from database import SessionLocal, Image as DBImage, get_session
from sqlalchemy import text
from pgvector.sqlalchemy import Vector
import tempfile
from model import MediaItem
from gpicker import download_media_items
from sqlalchemy.sql.expression import desc
from sqlalchemy import select, desc


class PhotoVectorStore:
    # Singleton instance
    def __init__(self, model_name="ViT-g-14", checkpoint="laion2b_s34b_b88k"):
        # Only initialize once
        print(f"Loading CLIP model: {model_name}, checkpoint: {checkpoint}")
        self.clip_embd = OpenCLIPEmbeddings(model_name=model_name, checkpoint=checkpoint)
        self.embedding_size = 1024  # Adjust based on your model's output
        self.initialized = True
            
    def download_image(self, url, local_path=None):
        """Download an image from URL to a local path or return as bytes"""
        try:
            response = requests.get(url, stream=True)
            response.raise_for_status()
            
            if local_path:
                os.makedirs(os.path.dirname(local_path), exist_ok=True)
                with open(local_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                return local_path
            else:
                # Return image bytes
                return io.BytesIO(response.content)
        except Exception as e:
            print(f"Error downloading image: {e}")
            return None
    
    def process_image(self, image_path_or_bytes):
        """Process an image file or bytes and return the embedding"""
        try:
            if isinstance(image_path_or_bytes, str):
                # It's a path
                embedding = self.clip_embd.embed_image([image_path_or_bytes])
            else:
                # It's bytes or file-like object
                with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
                    temp_path = temp.name
                    if hasattr(image_path_or_bytes, 'read'):
                        # File-like object
                        temp.write(image_path_or_bytes.read())
                    else:
                        # Bytes
                        temp.write(image_path_or_bytes)
                
                embedding = self.clip_embd.embed_image([temp_path])
                try:
                    os.unlink(temp_path)
                except:
                    pass
            
            return np.array(embedding).flatten()
        except Exception as e:
            print(f"Error processing image: {e}")
            return None
    
    def embed_text(self, text):
        """Embed a text query"""
        try:
            embedding = self.clip_embd.embed_documents([text])
            return np.array(embedding).flatten()
        except Exception as e:
            print(f"Error embedding text: {e}")
            return None
    
    def save_image_embedding(self, db_image, embedding):
        """Save image embedding to database"""
        try:
            db = SessionLocal()
            db_image.embedding = embedding.tolist()
            db.add(db_image)
            db.commit()
            db.refresh(db_image)
            db.close()
            return True
        except Exception as e:
            print(f"Error saving image embedding: {e}")
            return False
    
    def search_similar_images(self, text_query, album_id=None, limit=30) -> list[MediaItem]:
        """
        Search for images similar to text query
        
        Args:
            text_query: Text to search for
            album_id: Optional album ID to limit search to
            limit: Maximum number of results to return
            
        Returns:
            List of MediaItem objects representing the search results
        """
        try:
            text_embedding = self.embed_text(text_query)
            if text_embedding is None:
                return []
            
            session = next(get_session())
            # Get full image records to create MediaItems
            # Construct the query using select
            query = select(
                DBImage, 
                (1 - DBImage.embedding.cosine_distance(text_embedding)).label('similarity')
            ).where(DBImage.album_id == album_id)
            
            # Execute the query with order_by and limit
            result = session.exec(
                query.order_by(desc('similarity')).limit(limit)
            ).all()
            # Convert results to MediaItem objects
            media_items = []
            for row in result:
                # Create a MediaItem from the database record
                db_image_obj = row[0]
                media_item = MediaItem.from_db(db_image=db_image_obj)
                media_items.append(media_item)
            
            session.close()
            return media_items
            
        except Exception as e:
            print(f"Error searching images: {e}")
            return []

    def search_similar_images_by_text(self, text_query, album_id=None, limit=30, text_weight=0.6, image_weight=0.4) -> list[MediaItem]:
        """
        Search for images using both text and image embeddings
        
        Args:
            text_query: Text to search for
            album_id: Optional album ID to limit search to
            limit: Maximum number of results to return
            text_weight: Weight for text similarity (default: 0.6)
            image_weight: Weight for image similarity (default: 0.4)
            
        Returns:
            List of MediaItem objects representing the search results
        """
        try:
            # Generate embedding for the search query
            text_embedding = self.embed_text(text_query)
            if text_embedding is None:
                return []
            
            session = next(get_session())
            
            # Create a combined similarity expression based on both text and image embeddings
            # with proper weighting
            
            # We'll use a SQL expression that combines both similarity metrics
            # Using a weighted average of both similarities
            
            # For text embedding similarity
            text_similarity = text_weight * (1 - DBImage.description_embedding.cosine_distance(text_embedding))
            
            # For image embedding similarity
            image_similarity = image_weight * (1 - DBImage.embedding.cosine_distance(text_embedding))
            
            # Combine both similarities
            combined_similarity = text_similarity * image_similarity
            
            # Build the query - we'll handle NULL text embeddings in the WHERE clause
            base_query = select(
                DBImage, 
                combined_similarity.label('combined_similarity')
            ).where(DBImage.album_id == album_id)
            
            # Add a condition to handle cases where text_embedding might be NULL
            # If text_embedding is NULL, we'll only use image similarity with full weight
            null_text_query = select(
                DBImage,
                image_similarity.label('combined_similarity')
            ).where(
                (DBImage.album_id == album_id) & 
                (DBImage.description_embedding.is_(None))
            )
            
            # Union the two queries and order by similarity
            combined_query = base_query.union_all(null_text_query)
            
            # Execute the query with order_by and limit
            result = session.exec(
                base_query.order_by(desc('combined_similarity')).limit(limit)
            ).all()
            
            # Convert results to MediaItem objects with similarity scores
            media_items = []
            for row in result:
                db_image_obj = row[0]
                similarity = row[1]
                
                # Create MediaItem from the database record and add similarity to metadata
                media_item = MediaItem.from_db(db_image=db_image_obj)
                media_item.metadata['similarity'] = float(similarity)
                
                # Add text to metadata for debugging/reference
                if db_image_obj.description:
                    media_item.metadata['description'] = db_image_obj.description
                
                media_items.append(media_item)
            
            session.close()
            return media_items
            
        except Exception as e:
            print(f"Error searching images with text: {e}")
            import traceback
            traceback.print_exc()
            return []

    def search_similar_images_by_image(self, reference_album_id, target_album_id, limit=30) -> list[MediaItem]:
        """
        Search for images in a target album that are similar to images in a reference album
        
        Args:
            reference_album_id: ID of the album containing reference images (e.g., 'My Photos')
            target_album_id: ID of the album to search in
            limit: Maximum number of results to return per reference image
            
        Returns:
            List of MediaItem objects representing the search results
        """
        try:
            # First, get all images from the reference album
            session = next(get_session())
            reference_images_query = select(DBImage).where(DBImage.album_id == reference_album_id)
            reference_images = session.exec(reference_images_query).all()
            
            if not reference_images:
                print(f"No reference images found in album with ID: {reference_album_id}")
                session.close()
                return []
                
            # For each reference image, find similar images in target album
            all_similar_images = []
            
            reference_images_obj = []
            for ref_image in reference_images:
                ref_image_obj = ref_image[0]
                if ref_image_obj.embedding is None:
                    raise Exception(f"Reference image {ref_image_obj.filename} has no embedding, skipping...")
                reference_images_obj.append(ref_image_obj)
                
            # Use the embedding from all reference images to find similar images
            combined_similarity_expr = None
            
            for ref_image in reference_images_obj:
                similarity_term = (1 - DBImage.embedding.cosine_distance(ref_image.embedding))
                if combined_similarity_expr is None:
                    combined_similarity_expr = similarity_term
                else:
                    combined_similarity_expr = combined_similarity_expr * similarity_term
            
            query = select(
                DBImage,
                combined_similarity_expr.label('combined_similarity')
            ).where(DBImage.album_id == target_album_id)
            
            # Execute the query with order_by and limit
            result = session.exec(
                query.order_by(desc('combined_similarity')).limit(limit)
            ).all()
            # Convert results to MediaItem objects
            for row in result:
                db_image_obj = row[0]
                similarity = row[1]
                
                # Create MediaItem and add similarity to metadata
                media_item = MediaItem.from_db(db_image=db_image_obj)
                media_item.metadata['similarity'] = float(similarity)
                media_item.metadata['reference_image_id'] = ref_image_obj.id
                media_item.metadata['reference_image_filename'] = ref_image_obj.filename
                
                all_similar_images.append(media_item)
            
            session.close()
            
            return all_similar_images
            
        except Exception as e:
            print(f"Error searching for similar images by image: {e}")
            import traceback
            traceback.print_exc()
            return []

vector_store = PhotoVectorStore()

# Example usage of the class
if __name__ == "__main__":
    # Image URIs
    text_query = "The photos should have a couple, man and a woman."
    # output_images = vectorstore.search_similar_images(text_query=text_query, album_id='893de2cf-85f1-4d75-8014-3092fb09a401', limit=3)
    output_images = vector_store.search_similar_images_by_image(reference_album_id='854f0955-5be0-4a17-b019-7f050b2e2bc5', target_album_id='4ffc1577-79ac-48dd-b390-960d192d3c42', limit=5)
    download_media_items(media_items=output_images, destination_folder='temp_profile_photos')
    # Display results as MediaItem objects
    for i, img in enumerate(output_images):
        print(f"Result {i+1}:")
        print(f"  ID: {img.id}")
        print(f"  Filename: {img.filename}")
        print(f"  URL: {img.base_url}")
        print(f"  Similarity: {img.metadata.get('similarity')}")
        print()