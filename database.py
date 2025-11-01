import os
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, DateTime, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlmodel import Session, SQLModel, create_engine
from sqlalchemy.dialects.postgresql import ARRAY
from pgvector.sqlalchemy import Vector
import datetime
from sqlalchemy import text
from typing import List

# Get database config from environment or use defaults
DB_USER = os.environ.get("DB_USER", "postgres")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "postgres")
DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_PORT = os.environ.get("DB_PORT", "5432")
DB_NAME = os.environ.get("DB_NAME", "image_store")

# Create database engine
SQLALCHEMY_DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(SQLALCHEMY_DATABASE_URL)

# Create session for database operations
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create base class for database models
Base = declarative_base()

# Function to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_session():
    try:
        with Session(engine) as session:
            yield session
    except Exception as e:
        # Catch all other generic exceptions
        _jsonResponse = {
            "valid": False,
            "content": "Something went wrong. Check database connection.",
            "stacktrace": str(e),
        }
        raise Exception(status_code=500, detail=_jsonResponse)
    finally:
        session.close()


# Database models
class Album(Base):
    __tablename__ = "albums"

    id = Column(String, primary_key=True)
    title = Column(String, index=True)
    item_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.datetime.now)
    updated_at = Column(DateTime, default=datetime.datetime.now, onupdate=datetime.datetime.now)
    
    # Relationship with images
    images = relationship("Image", back_populates="album", cascade="all, delete-orphan")

class Image(Base):
    __tablename__ = "images"

    id = Column(String, primary_key=True)
    album_id = Column(String, ForeignKey("albums.id"))
    filename = Column(String, index=True)
    base_url = Column(String)
    mime_type = Column(String)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.now)
    embedding = Column(Vector(1024))  # Adjust dimension based on your embedding model
    description = Column(Text, nullable=True)  # Adding text column for image descriptions
    description_embedding = Column(Vector(1024), nullable=True)  # Adding embedding for text
    
    # Relationship with album
    album = relationship("Album", back_populates="images")

# Create all tables in the database
def create_tables():
    Base.metadata.create_all(bind=engine)

def ensure_vector_extension():
    """Make sure vector extension is enabled before creating tables"""
    try:
        db = next(get_db())
        db.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        db.commit()
        db.close()
        print("Vector extension enabled")
        return True
    except Exception as e:
        print(f"Error enabling vector extension: {e}")
        return False

def get_album_image_descriptions(album_id: str, limit: int = 200) -> List[str]:
    """
    Get text descriptions from images in an album
    
    Args:
        album_id: ID of the album to get descriptions from
        limit: Maximum number of descriptions to return
        
    Returns:
        List of text descriptions from images in the album
    """
    try:
        db = next(get_db())
        image_texts = db.query(Image.description).filter(
            Image.album_id == album_id,
            Image.description.isnot(None)  # Only get images with text descriptions
        ).limit(limit).all()  # Limit to avoid too much context
        
        # Create a context summary from the image descriptions
        context_texts = [text[0] for text in image_texts if text[0]]
        
        db.close()
        return context_texts
    except Exception as e:
        print(f"Error getting album image descriptions: {e}")
        return []

