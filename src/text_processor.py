import re
from typing import List, Dict, Any, Optional
import os


class TextProcessor:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize text processor for chunking large documents.
        
        Args:
            chunk_size: Target size for each text chunk (in characters)
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def clean_gutenberg_text(self, text: str) -> tuple[str, Dict[str, str]]:
        """
        Clean Project Gutenberg text and extract metadata.
        
        Args:
            text: Raw text from Project Gutenberg
            
        Returns:
            Tuple of (cleaned_text, metadata)
        """
        lines = text.split('\n')
        
        # Extract metadata from header
        metadata = {}
        content_start_idx = 0
        
        # Look for key metadata in the first 50 lines
        for i, line in enumerate(lines[:50]):
            line = line.strip()
            if line.startswith('Title:'):
                metadata['title'] = line.replace('Title:', '').strip()
            elif line.startswith('Author:'):
                metadata['author'] = line.replace('Author:', '').strip()
            elif line.startswith('Language:'):
                metadata['language'] = line.replace('Language:', '').strip()
            elif line.startswith('Release date:'):
                metadata['release_date'] = line.replace('Release date:', '').strip()
            elif '*** START OF' in line and 'PROJECT GUTENBERG' in line:
                content_start_idx = i + 1
                break
        
        # Find the end of content (before Project Gutenberg footer)
        content_end_idx = len(lines)
        for i in range(len(lines) - 1, -1, -1):
            if '*** END OF' in lines[i] and 'PROJECT GUTENBERG' in lines[i]:
                content_end_idx = i
                break
        
        # Extract main content
        if content_start_idx > 0:
            content_lines = lines[content_start_idx:content_end_idx]
        else:
            # Fallback: skip first 30 lines if no clear start marker
            content_lines = lines[30:content_end_idx]
        
        # Join and clean the text
        cleaned_text = '\n'.join(content_lines)
        
        # Remove excessive whitespace
        cleaned_text = re.sub(r'\n\s*\n\s*\n', '\n\n', cleaned_text)
        cleaned_text = re.sub(r' +', ' ', cleaned_text)
        
        return cleaned_text.strip(), metadata
    
    def chunk_text_by_sentences(self, text: str, max_chunk_size: int = None) -> List[str]:
        """
        Chunk text by sentences while respecting max chunk size.
        
        Args:
            text: Text to chunk
            max_chunk_size: Maximum characters per chunk (defaults to self.chunk_size)
            
        Returns:
            List of text chunks
        """
        if max_chunk_size is None:
            max_chunk_size = self.chunk_size
        
        # Split into sentences (basic sentence boundary detection)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            # If adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) + 1 > max_chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    
                    # Start new chunk with overlap from previous chunk
                    overlap_words = current_chunk.split()[-self.chunk_overlap//5:]  # Rough word-based overlap
                    current_chunk = ' '.join(overlap_words) + ' ' + sentence if overlap_words else sentence
                else:
                    # Single sentence is too long, split it
                    if len(sentence) > max_chunk_size:
                        words = sentence.split()
                        temp_chunk = ""
                        for word in words:
                            if len(temp_chunk) + len(word) + 1 > max_chunk_size:
                                if temp_chunk:
                                    chunks.append(temp_chunk.strip())
                                temp_chunk = word
                            else:
                                temp_chunk += " " + word if temp_chunk else word
                        current_chunk = temp_chunk
                    else:
                        current_chunk = sentence
            else:
                current_chunk += " " + sentence if current_chunk else sentence
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def chunk_text_by_paragraphs(self, text: str) -> List[str]:
        """
        Chunk text by paragraphs, combining small paragraphs.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            # If adding this paragraph would exceed chunk size
            if len(current_chunk) + len(paragraph) + 2 > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = paragraph
                else:
                    # Single paragraph is too long, chunk it by sentences
                    sentence_chunks = self.chunk_text_by_sentences(paragraph)
                    chunks.extend(sentence_chunks)
            else:
                current_chunk += "\n\n" + paragraph if current_chunk else paragraph
        
        # Add the last chunk
        if current_chunk.strip():
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def process_book_file(self, file_path: str, chunking_method: str = "paragraphs") -> tuple[List[str], Dict[str, Any]]:
        """
        Process a book file and return chunks with metadata.
        
        Args:
            file_path: Path to the text file
            chunking_method: "paragraphs" or "sentences"
            
        Returns:
            Tuple of (chunks, metadata)
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()
        
        # Clean the text and extract metadata
        cleaned_text, metadata = self.clean_gutenberg_text(raw_text)
        
        # Add processing info to metadata
        metadata['source_file'] = os.path.basename(file_path)
        metadata['chunk_size'] = self.chunk_size
        metadata['chunk_overlap'] = self.chunk_overlap
        metadata['chunking_method'] = chunking_method
        
        # Chunk the text
        if chunking_method == "sentences":
            chunks = self.chunk_text_by_sentences(cleaned_text)
        else:
            chunks = self.chunk_text_by_paragraphs(cleaned_text)
        
        # Filter out separator chunks and very short chunks
        filtered_chunks = []
        for chunk in chunks:
            chunk = chunk.strip()
            
            # Skip empty or very short chunks
            if len(chunk) < 10:
                continue
                
            # Skip separator-only chunks
            if chunk in ['* * *', '***', '* *', '**', '*']:
                continue
                
            # Clean up chunks that start with separators
            if chunk.startswith('* * *'):
                chunk = chunk.replace('* * *', '').strip()
                if len(chunk) < 10:  # Skip if nothing meaningful left
                    continue
                    
            # Skip chapter headers that are too short
            if chunk.startswith('CHAPTER') and len(chunk) < 50:
                continue
                
            # Skip standalone section headers
            if (chunk.startswith('_') and chunk.endswith('_') and 
                len(chunk) < 100 and chunk.count('_') == 2):
                continue
                
            filtered_chunks.append(chunk)
        
        metadata['total_chunks'] = len(filtered_chunks)
        metadata['filtered_chunks'] = len(chunks) - len(filtered_chunks)
        metadata['original_length'] = len(raw_text)
        metadata['cleaned_length'] = len(cleaned_text)
        
        return filtered_chunks, metadata