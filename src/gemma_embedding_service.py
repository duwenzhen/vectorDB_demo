from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union, Optional
import os
from dotenv import load_dotenv


class GemmaEmbeddingService:
    def __init__(
        self, 
        model_name: str = "google/embeddinggemma-300m",
        cache_folder: str = "/media/wenzhen/SSD1T/huggingface_models",
        token: Optional[str] = None
    ):
        """
        Initialize the EmbeddingGemma service.
        
        Args:
            model_name: HuggingFace model name
            cache_folder: Local cache directory for models
            token: HuggingFace token. If not provided, will look for HUGGINGFACE_TOKEN env var
        """
        # Load environment variables
        load_dotenv()
        
        # Get HuggingFace token from parameter or environment
        if token is None:
            token = os.getenv('HUGGINGFACE_TOKEN')
        
        if not token:
            raise ValueError(
                "HuggingFace token is required. Please provide it as a parameter or set HUGGINGFACE_TOKEN environment variable."
            )
        
        self.model_name = model_name
        self.cache_folder = cache_folder
        self.token = token
        
        print(f"🚀 Loading EmbeddingGemma model: {model_name}")
        print(f"   Cache folder: {cache_folder}")
        
        try:
            # Create cache directory if it doesn't exist
            os.makedirs(cache_folder, exist_ok=True)
            
            # Load the model
            self.model = SentenceTransformer(
                model_name,
                cache_folder=cache_folder,
                token=token
            )
            
            print(f"✅ EmbeddingGemma model loaded successfully!")
            print(f"   Model: {model_name}")
            print(f"   Embedding dimension: {self.get_embedding_dimension()}")
            
        except Exception as e:
            print(f"❌ Failed to load EmbeddingGemma model: {e}")
            raise
    
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Convert text(s) to vector embeddings.
        
        Args:
            text: Single text string or list of text strings
            
        Returns:
            numpy array of embeddings
        """
        if isinstance(text, str):
            text = [text]
        
        try:
            embeddings = self.model.encode(text, convert_to_numpy=True)
            return embeddings
        except Exception as e:
            print(f"❌ Error encoding text: {e}")
            # Return zero embeddings as fallback
            dim = self.get_embedding_dimension()
            return np.zeros((len(text), dim), dtype=np.float32)
    
    def encode_single(self, text: str) -> np.ndarray:
        """
        Convert a single text to vector embedding.
        
        Args:
            text: Text string to encode
            
        Returns:
            1D numpy array representing the embedding
        """
        embeddings = self.encode_text([text])
        return embeddings[0]
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings produced by the model.
        
        Returns:
            Integer dimension of embedding vectors
        """
        return self.model.get_sentence_embedding_dimension()
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity score between -1 and 1
        """
        embeddings = self.encode_text([text1, text2])
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(similarity)
    
    def get_model_info(self) -> dict:
        """
        Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.get_embedding_dimension(),
            "cache_folder": self.cache_folder,
            "model_type": "EmbeddingGemma",
            "provider": "Google/HuggingFace"
        }
    
    @staticmethod
    def test_model_loading(
        model_name: str = "google/embeddinggemma-300m",
        cache_folder: str = "/media/wenzhen/SSD1T/huggingface_models", 
        token: Optional[str] = None
    ) -> bool:
        """
        Test if the model can be loaded successfully.
        
        Args:
            model_name: HuggingFace model name
            cache_folder: Cache directory
            token: HuggingFace token
            
        Returns:
            True if model loads successfully, False otherwise
        """
        try:
            print(f"🧪 Testing EmbeddingGemma model loading...")
            
            # Load environment variables
            load_dotenv()
            if token is None:
                token = os.getenv('HUGGINGFACE_TOKEN')
            
            if not token:
                print("❌ No HuggingFace token provided")
                return False
            
            # Try to load the model
            test_service = GemmaEmbeddingService(
                model_name=model_name,
                cache_folder=cache_folder,
                token=token
            )
            
            # Try a simple encoding
            test_embedding = test_service.encode_single("test")
            
            if len(test_embedding) > 0:
                print("✅ EmbeddingGemma test successful!")
                return True
            else:
                print("❌ EmbeddingGemma test failed: empty embedding")
                return False
                
        except Exception as e:
            print(f"❌ EmbeddingGemma test failed: {e}")
            return False