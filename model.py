#!/usr/bin/env python3
"""
MediaItem Model

This module defines the MediaItem class, which serves as a unified format for media items
regardless of whether they come from the database or Google Photos API.
"""

from typing import Dict, Any, Optional, List, Union
from datetime import datetime
import json
from database import Image as DBImage


class MediaItem:
    """
    A unified representation of a media item (photo/video) that can be constructed
    from either database objects or Google Photos API responses.
    """

    def __init__(
        self,
        id: str,
        filename: str,
        base_url: str,
        mime_type: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
        album_id: Optional[str] = None,
        created_at: Optional[datetime] = None,
        source: str = "unknown",
        embedding: Optional[List[float]] = None,
        description: Optional[str] = None,
        description_embedding: Optional[List[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize a MediaItem object.
        
        Args:
            id: Unique identifier (either database ID or Google Photos ID)
            filename: Name of the media file
            url: URL to access the media (baseUrl from Google or base_url from DB)
            mime_type: MIME type of the media
            width: Width of the image/video in pixels
            height: Height of the image/video in pixels
            description: Optional description of the media
            album_id: ID of the album containing this media (if any)
            created_at: Creation timestamp
            source: Source of the media item ('database', 'google_photos', or 'unknown')
            embedding: Vector embedding for the image (if available)
            text: Text description/summary of the image (if available)
            text_embedding: Vector embedding for the text description (if available)
            metadata: Additional metadata about the media
        """
        self.id = id
        self.filename = filename
        self.base_url = base_url
        self.mime_type = mime_type
        self.width = width
        self.height = height
        self.description = description
        self.album_id = album_id
        self.created_at = created_at
        self.source = source
        self.embedding = embedding
        self.description_embedding = description_embedding
        self.metadata = metadata or {}

    @classmethod
    def from_db(cls, db_image: DBImage) -> 'MediaItem':
        """
        Create a MediaItem from a database Image object.
        
        Args:
            db_image: Database Image object
            
        Returns:
            MediaItem instance
        """
        return cls(
            id=db_image.id,
            filename=db_image.filename,
            mime_type=db_image.mime_type,
            width=db_image.width,
            height=db_image.height,
            description=db_image.description,
            album_id=db_image.album_id,
            created_at=db_image.created_at,
            source="database",
            embedding=db_image.embedding,
            description_embedding=db_image.description_embedding,
            base_url=db_image.base_url
        )
    
    @classmethod
    def from_google_photos(cls, google_item: Dict[str, Any]) -> 'MediaItem':
        """
        Create a MediaItem from a Google Photos API response.
        
        Args:
            google_item: Google Photos API response for a media item
            
        Returns:
            MediaItem instance
        """
        media_file = google_item.get('mediaFile', {})
        metadata = media_file.get('mediaFileMetadata', {})
        
        # Parse creation time if available
        created_at = None
        if 'createTime' in google_item:
            try:
                created_at = datetime.fromisoformat(google_item['createTime'].replace('Z', '+00:00'))
            except (ValueError, TypeError):
                pass
        
        return cls(
            id=google_item.get('id', ''),
            filename=media_file.get('filename', ''),
            mime_type=media_file.get('mimeType', ''),
            width=metadata.get('width'),
            height=metadata.get('height'),
            created_at=created_at,
            source="google_photos",
            metadata={
                'cameraMake': metadata.get('cameraMake'),
                'cameraModel': metadata.get('cameraModel'),
                'photoMetadata': metadata.get('photoMetadata'),
                'type': google_item.get('type')
            },
            base_url=media_file.get('baseUrl', '')
        )

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'MediaItem':
        """
        Create a MediaItem from a dictionary (useful for deserialization).
        
        Args:
            data: Dictionary containing MediaItem attributes
            
        Returns:
            MediaItem instance
        """
        # Convert created_at string back to datetime if needed
        created_at = data.get('created_at')
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at)
            except (ValueError, TypeError):
                created_at = None
        
        return cls(
            id=data.get('id', ''),
            filename=data.get('filename', ''),
            base_url=data.get('base_url', ''),
            mime_type=data.get('mime_type', ''),
            width=data.get('width'),
            height=data.get('height'),
            description=data.get('description'),
            album_id=data.get('album_id'),
            created_at=created_at,
            source=data.get('source', 'unknown'),
            embedding=data.get('embedding'),
            description_embedding=data.get('description_embedding'),
            metadata=data.get('metadata'),
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert the MediaItem to a dictionary (useful for serialization).
        
        Returns:
            Dictionary representation of the MediaItem
        """
        result = {
            'id': self.id,
            'filename': self.filename,
            'base_url': self.base_url,
            'mime_type': self.mime_type,
            'width': self.width,
            'height': self.height,
            'description': self.description,
            'album_id': self.album_id,
            'source': self.source,
            'metadata': self.metadata,
        }
        
        # Handle datetime serialization
        if self.created_at:
            result['created_at'] = self.created_at.isoformat()
        else:
            result['created_at'] = None
            
        # Only include embedding if available
        if self.embedding is not None:
            result['embedding'] = self.embedding
            
        # Only include text_embedding if available
        if self.description_embedding is not None:
            result['description_embedding'] = self.description_embedding
            
        return result

    def to_json(self) -> str:
        """
        Convert the MediaItem to a JSON string.
        
        Returns:
            JSON string representation of the MediaItem
        """
        return json.dumps(self.to_dict(), default=str)
    
    def to_db_image(self) -> Dict[str, Any]:
        """
        Convert the MediaItem to a format suitable for database storage.
        Used when creating or updating database records.
        
        Returns:
            Dictionary with fields mapped to database Image model
        """
        return {
            'id': self.id,
            'album_id': self.album_id,
            'filename': self.filename,
            'base_url': self.base_url,
            'mime_type': self.mime_type,
            'description': self.description,
            'width': self.width,
            'height': self.height,
            'embedding': self.embedding,
            'description_embedding': self.description_embedding
        }