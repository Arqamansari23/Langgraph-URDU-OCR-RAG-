import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
import tempfile
import shutil
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import torch
from pathlib import Path
from PIL import Image
import pdf2image
from read import text_recognizer
from model import Model
from utils import CTCLabelConverter
from ultralytics import YOLO
import re
from dotenv import load_dotenv
from typing import List
import gc
import threading
from queue import Queue
import psutil
import json

# LangChain imports
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import Tool
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'output'
app.config['VECTOR_STORE_FOLDER'] = 'vector_store'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs(app.config['VECTOR_STORE_FOLDER'], exist_ok=True)

# Global variables to store models and RAG system
recognition_model = None
detection_model = None
converter = None
device = None
book_library = {}  # Store multiple books and their RAG systems
current_selected_book = None
book_library_file = "book_library.json"


# Status queues for real-time updates
ocr_status_queue = Queue()
rag_status_queue = Queue()

# Configuration constants - Enhanced for better context coverage
RETRIEVAL_K = 40             # Number of chunks to retrieve (increased from 15)
CHUNK_SIZE = 3000            # Size of text chunks (increased from 2000)
CHUNK_OVERLAP = 800          # Overlap between chunks (increased from 500)

def detect_query_language(query: str) -> str:
    """
    Detect the language of the query.
    Returns: 'urdu_script', 'roman_urdu', or 'english'
    """
    # Check for Urdu script characters
    urdu_chars = ['ا', 'ب', 'پ', 'ت', 'ٹ', 'ث', 'ج', 'چ', 'ح', 'خ', 'د', 'ڈ', 'ذ',
                  'ر', 'ڑ', 'ز', 'ژ', 'س', 'ش', 'ص', 'ض', 'ط', 'ظ', 'ع', 'غ', 'ف',
                  'ق', 'ک', 'گ', 'ل', 'م', 'ن', 'ں', 'و', 'ہ', 'ھ', 'ء', 'ی', 'ے']

    if any(char in query for char in urdu_chars):
        return 'urdu_script'

    # Check for Roman Urdu keywords
    roman_urdu_keywords = [
    # Existing
    'kia', 'hai', 'mein', 'kitab', 'ke', 'ka', 'ki', 'se', 'ko',
    'aur', 'yeh', 'wo', 'ap', 'hum', 'tum', 'us', 'tha', 'thi',
    'hain', 'ho', 'hon', 'na', 'nahi', 'likha', 'bare', 'kya', 'kaise',
    'kyun', 'kab', 'kahan', 'kaun', 'dikhao', 'batao', 'sunao',

    # Added — Safe common Roman Urdu words
    'wala', 'wali', 'wale', 'tha', 'thi', 'the', 'thaen',
    'kar', 'karo', 'kara', 'karta', 'kartay', 'karna', 'karne', 'kiya', 'kiye',
    'rakho', 'rakha', 'rakhi', 'rakhta',
    'chahiye', 'chahiay', 'mil', 'mila', 'mile', 'mujhe', 'tumhe', 'humein', 'hamain',
    'acha', 'achha', 'bura', 'buri', 'sahi', 'galat',
    'dekho', 'dekha', 'dekhi', 'bolo', 'bola', 'boli', 'sun', 'suna', 'suni',
    'chalo', 'chala', 'chal', 'gaya', 'gayi', 'gaye',
    'abhi', 'kal', 'aj', 'aaj', 'pehle', 'baad', 'phir', 'dobara', 'kabhi', 'hamesha',
    'zindagi', 'duniya', 'insaan', 'khuda', 'allah', 'dua', 'ibadat',
    'mazid', 'kam', 'zyada', 'acha', 'bura', 'sabaq', 'seekho',
    'masla', 'sawal', 'jawab', 'soch', 'samajh', 'samjha', 'samjho',
    'shukar', 'jazak', 'barak', 'khair', 'ameen',
    'khush', 'udaas', 'afsos', 'mushkil', 'asan', 'zahir', 'bataya',
    'lekin', 'magar', 'agar', 'jab', 'jabtak', 'warna', 'kyunki',
    'sirf', 'bas', 'bilkul', 'thoda', 'zyada', 'kam', 'pura',
    'ghar', 'dost', 'kitna', 'kitni', 'kuch', 'sab', 'har', 'koi', 'meri', 'tera', 'tumhara',
    'unhon', 'unke', 'unki', 'unka', 'unka', 'unki', 'inka', 'inki', 'inke',
    'andar', 'bahar', 'upar', 'neeche', 'pas', 'samne', 'peeche',
    'so', 'soya', 'ja', 'jao', 'jana', 'jane', 'jata', 'jati', 'jate',
    'de', 'do', 'diya', 'di', 'dee', 'dein', 'dena', 'dene',
    'lo', 'le', 'liya', 'li', 'lee', 'lein', 'lene',
    'aao', 'aaya', 'aayi', 'aaye', 'ana', 'ane',
    'chhodo', 'chhoda', 'chhodi', 'niklo', 'nikla', 'nikli',
    'baitho', 'baitha', 'baithi', 'socho', 'socha', 'sochi',
    'pata', 'maloom', 'samajh', 'samjha', 'samjhi', 'samjho',
    'qadar', 'naseeb', 'taqdeer', 'iman', 'kufr', 'insaf', 'zulm',
    'sabse', 'behtar', 'barha', 'chhota', 'bada', 'naya', 'purana',
    'shuru', 'khatam', 'akhri', 'pehla', 'dusra', 'teesra',
    'roz', 'hafta', 'mahina', 'saal', 'subha', 'shaam', 'raat', 'din',
    'aapas', 'baat', 'bat', 'baatein', 'baaton', 'bata',
    'mujh', 'tu', 'tera', 'teri', 'tumhara', 'apna', 'apni', 'apne',
]


    query_lower = query.lower()

    # Split query into words for better analysis
    words = query_lower.split()

    # Remove common punctuation for cleaner word matching
    import string
    words = [word.strip(string.punctuation) for word in words]

    # Define STRONG Roman Urdu indicators (words that are clearly Urdu, not English)
    strong_roman_urdu_keywords = {
        # Question words
        'kia', 'kya', 'kyun', 'kaise', 'kab', 'kahan', 'kaun', 'kis', 'kiski', 'kiske',

        # Common verbs
        'hai', 'hain', 'tha', 'thi', 'the', 'ho', 'hon', 'hoga', 'hogi', 'honge',
        'likha', 'likhi', 'likhe', 'dikhao', 'batao', 'sunao', 'dekho', 'dekha',
        'karo', 'kara', 'karna', 'karne', 'kiya', 'kiye', 'karein',
        'chahiye', 'chahiay',

        # Prepositions/postpositions
        'mein', 'par', 'tak', 'bare', 'wala', 'wali', 'wale',

        # Pronouns (excluding ones that overlap with English)
        'mujhe', 'tumhe', 'humein', 'hamain', 'unka', 'uski', 'uske',
        'apna', 'apni', 'apne', 'tera', 'teri', 'tumhara', 'tumhari',

        # Conjunctions/particles
        'aur', 'lekin', 'magar', 'agar', 'kyunki', 'jabki', 'jab', 'phir',

        # Common nouns
        'kitab', 'kitaab', 'safha', 'baat', 'baatein', 'sach', 'jhoot',
        'zindagi', 'duniya', 'insaan', 'shakhs',

        # Adjectives/adverbs
        'acha', 'achha', 'bura', 'sahi', 'galat', 'zyada', 'kam', 'thoda', 'bahut',
        'bilkul', 'sirf', 'bas', 'abhi', 'pehle', 'baad',

        # Religious/cultural terms
        'khuda', 'allah', 'dua', 'namaz', 'roza', 'ibadat',
        'musalman', 'iman', 'kufr',

        # Verbs (more specific)
        'samjho', 'samjha', 'samajh', 'maloom', 'pata',
        'bolo', 'bola', 'boli', 'suno', 'suna', 'suni',
        'chalo', 'chala', 'chal', 'gaya', 'gayi', 'gaye',
        'aaya', 'aayi', 'aaye', 'aao', 'jao', 'jana', 'jane',

        # More specific words
        'sabaq', 'seekho', 'parho', 'padho', 'mazid', 'khair',
        'shukar', 'jazak', 'barak', 'ameen',
    }

    # Words to EXCLUDE (common English words that should NOT trigger Roman Urdu)
    english_exclusions = {
        'is', 'in', 'me', 'us', 'so', 'no', 'na', 'he', 'she', 'we', 'it',
        'the', 'a', 'an', 'of', 'to', 'for', 'and', 'or', 'but',
        'what', 'who', 'where', 'when', 'why', 'how',
        'this', 'that', 'these', 'those',
        'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'do', 'does', 'did',
        'can', 'could', 'will', 'would', 'should', 'may', 'might',
        'tell', 'about', 'name', 'author', 'book', 'page', 'context',
        'show', 'display', 'write', 'read', 'give', 'take',
    }

    # Filter out English words before checking
    potential_urdu_words = [word for word in words if word not in english_exclusions and len(word) > 1]

    # Count how many STRONG Roman Urdu keywords are present
    roman_urdu_matches = sum(1 for word in potential_urdu_words if word in strong_roman_urdu_keywords)

    # Decision logic:
    # - If 2 or more strong Roman Urdu words found → Roman Urdu
    # - If only 1 match but query is short (≤4 words) and specific → might be Roman Urdu
    # - Otherwise → English

    if roman_urdu_matches >= 2:
        return 'roman_urdu'

    # For short queries with 1 strong match, check if it's a dominant Urdu word
    if roman_urdu_matches == 1 and len(words) <= 4:
        # Check if the matched word is a core Urdu question word
        core_urdu_questions = {'kia', 'kya', 'kitab', 'kitaab', 'mein', 'likha', 'hai'}
        if any(word in core_urdu_questions for word in potential_urdu_words):
            return 'roman_urdu'

    # Default to English
    return 'english'


def setup_models():
    """Initialize OCR models"""
    global recognition_model, detection_model, converter, device
    import torch  # Add explicit import

    print("Loading models...")

    # Load vocabulary
    with open("UrduGlyphs.txt", "r", encoding="utf-8") as file:
        content = file.readlines()
    content = ''.join([str(elem).strip('\n') for elem in content])
    content = content + " "

    # Model configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    converter = CTCLabelConverter(content)
    recognition_model = Model(num_class=len(converter.character), device=device)
    recognition_model = recognition_model.to(device)
    recognition_model.load_state_dict(torch.load("best_norm_ED.pth", map_location=device, weights_only=True))
    recognition_model.eval()

    # Load YOLO model with PyTorch 2.6+ compatibility
    print("Loading YOLO detection model...")
    
    try:
        # For PyTorch 2.6+: Add safe globals for YOLO model classes
        try:
            import torch.serialization
            # Add YOLO model classes to safe globals
            torch.serialization.add_safe_globals([
                'ultralytics.nn.tasks.DetectionModel',
                'ultralytics.nn.modules.block.C2f',
                'ultralytics.nn.modules.block.SPPF',
                'ultralytics.nn.modules.conv.Conv',
                'ultralytics.nn.modules.head.Detect',
            ])
            print("Added YOLO classes to PyTorch safe globals")
        except Exception as e:
            print(f"Note: Could not add safe globals (might not be needed): {e}")
        
        # Now load the YOLO model
        detection_model = YOLO("yolov8m_UrduDoc.pt")
        
    except Exception as e:
        print(f"Error loading YOLO with safe globals, trying alternative method: {e}")
        
        # Alternative: Temporarily set weights_only to False for trusted YOLO model
        import torch
        original_load = torch.load
        
        def load_with_weights_only_false(*args, **kwargs):
            kwargs['weights_only'] = False
            return original_load(*args, **kwargs)
        
        # Monkey patch torch.load temporarily
        torch.load = load_with_weights_only_false
        
        try:
            detection_model = YOLO("yolov8m_UrduDoc.pt")
            print("YOLO model loaded successfully with weights_only=False")
        finally:
            # Restore original torch.load
            torch.load = original_load

    print("OCR models loaded successfully!")

    print("All models loaded successfully!")

    return recognition_model, detection_model, converter, device

def clear_status_queues():
    """Clear all status queues"""
    while not ocr_status_queue.empty():
        try:
            ocr_status_queue.get_nowait()
        except:
            pass
    
    while not rag_status_queue.empty():
        try:
            rag_status_queue.get_nowait()
        except:
            pass

def get_optimal_batch_size():
    """Dynamically calculate optimal batch size based on available memory"""
    try:
        # Get available memory in GB
        available_memory = psutil.virtual_memory().available / (1024**3)
        
        # Conservative batch size calculation
        # Assume each page uses ~20MB at 200 DPI
        if available_memory > 8:
            return 10  # For systems with >8GB RAM
        elif available_memory > 4:
            return 5   # For systems with >4GB RAM
        else:
            return 2   # For systems with limited RAM
    except:
        return 3  # Default safe batch size

def pdf_to_images_batch(pdf_path, start_page, end_page, batch_size=None, dpi=200):
    """Convert PDF pages to images in batches to manage memory"""
    if batch_size is None:
        batch_size = get_optimal_batch_size()
    
    try:
        # Get total page count first
        with open(pdf_path, 'rb') as f:
            import PyPDF2
            try:
                reader = PyPDF2.PdfReader(f)
                total_pages = len(reader.pages)
            except:
                # Fallback: convert first page to get total count
                temp_images = pdf2image.convert_from_path(pdf_path, dpi=dpi, first_page=1, last_page=1)
                del temp_images
                # Use pdf2image to get total pages
                info = pdf2image.pdfinfo_from_path(pdf_path)
                total_pages = info['Pages']
    except:
        # If we can't get page count, proceed with conversion
        total_pages = end_page
    
    # Adjust end_page if necessary
    if end_page > total_pages:
        end_page = total_pages
    
    status_message = f"Converting PDF pages {start_page}-{end_page} in batches of {batch_size}..."
    ocr_status_queue.put(status_message)
    rag_status_queue.put(status_message)
    print(status_message)
    
    # Process in batches
    all_images = []
    
    for batch_start in range(start_page, end_page + 1, batch_size):
        batch_end = min(batch_start + batch_size - 1, end_page)
        
        status_message = f"Loading batch: pages {batch_start}-{batch_end}"
        ocr_status_queue.put(status_message)
        rag_status_queue.put(status_message)
        print(status_message)
        
        try:
            # Convert batch of pages
            batch_images = pdf2image.convert_from_path(
                pdf_path, 
                dpi=dpi,
                first_page=batch_start,
                last_page=batch_end
            )
            
            all_images.extend(batch_images)
            
            status_message = f"Loaded {len(batch_images)} pages from batch {batch_start}-{batch_end}"
            ocr_status_queue.put(status_message)
            rag_status_queue.put(status_message)
            print(status_message)
            
        except Exception as e:
            error_msg = f"Error converting batch {batch_start}-{batch_end}: {e}"
            ocr_status_queue.put(error_msg)
            rag_status_queue.put(error_msg)
            print(error_msg)
            continue
    
    status_message = f"Successfully converted {len(all_images)} total pages"
    ocr_status_queue.put(status_message)
    rag_status_queue.put(status_message)
    print(status_message)
    
    return all_images

def process_image_with_memory_management(image, recognition_model, detection_model, converter, device, actual_page_num):
    """Process a single image with memory management"""
    status_message = f"Processing page {actual_page_num}..."
    ocr_status_queue.put(status_message)
    rag_status_queue.put(status_message)
    print(status_message)
    
    try:
        # Line Detection
        detection_results = detection_model.predict(
            source=image, 
            conf=0.2, 
            imgsz=1280, 
            save=False, 
            nms=True, 
            device=device,
            verbose=False
        )
        
        if len(detection_results[0].boxes) == 0:
            status_message = f"Page {actual_page_num}: No text detected"
            ocr_status_queue.put(status_message)
            rag_status_queue.put(status_message)
            return "No text detected in this image."
        
        bounding_boxes = detection_results[0].boxes.xyxy.cpu().numpy().tolist()
        bounding_boxes.sort(key=lambda x: x[1])  # Sort by y-coordinate (top to bottom)
        
        # Process lines in smaller batches to manage memory
        texts = []
        line_batch_size = 10  # Process 10 lines at a time
        
        for i in range(0, len(bounding_boxes), line_batch_size):
            batch_boxes = bounding_boxes[i:i + line_batch_size]
            
            # Crop the detected lines for this batch
            cropped_images = []
            for box in batch_boxes:
                cropped_images.append(image.crop(box))
            
            # Recognize the text for this batch
            for img in cropped_images:
                text = text_recognizer(img, recognition_model, converter, device)
                texts.append(text)
            
            # Clear cropped images from memory
            del cropped_images
            
            # Force garbage collection periodically
            if i % (line_batch_size * 3) == 0:
                gc.collect()
        
        # Join the text
        result = "\n".join(texts)
        status_message = f"Page {actual_page_num} processed successfully ({len(texts)} lines)"
        ocr_status_queue.put(status_message)
        rag_status_queue.put(status_message)
        print(status_message)
        
        return result
        
    except Exception as e:
        error_msg = f"Error processing page {actual_page_num}: {e}"
        ocr_status_queue.put(error_msg)
        rag_status_queue.put(error_msg)
        print(error_msg)
        return f"Error processing page: {e}"
    finally:
        # Force garbage collection after each page
        gc.collect()

def process_pdf_batch(pdf_path, start_page=1, end_page=None, output_file="output.txt", batch_size=None):
    """Process PDF with batch processing for memory efficiency"""
    # Setup models if not already loaded
    global recognition_model, detection_model, converter, device
    if recognition_model is None:
        setup_models()
    
    if batch_size is None:
        batch_size = get_optimal_batch_size()
    
    # Get total page count and validate range
    try:
        info = pdf2image.pdfinfo_from_path(pdf_path)
        total_pages = info['Pages']
        
        if end_page is None or end_page > total_pages:
            end_page = total_pages
            
        # Ensure valid range
        start_page = max(1, start_page)
        end_page = min(total_pages, end_page)
        
    except Exception as e:
        error_msg = f"Error getting PDF info: {e}"
        ocr_status_queue.put(error_msg)
        rag_status_queue.put(error_msg)
        print(error_msg)
        return None
    
    status_message = f"Starting batch processing for pages {start_page}-{end_page} (Total: {total_pages} pages)"
    ocr_status_queue.put(status_message)
    rag_status_queue.put(status_message)
    print(status_message)
    
    all_text = []
    
    # Process PDF in page batches
    for batch_start in range(start_page, end_page + 1, batch_size):
        batch_end = min(batch_start + batch_size - 1, end_page)
        
        status_message = f"Processing batch: pages {batch_start}-{batch_end}"
        ocr_status_queue.put(status_message)
        rag_status_queue.put(status_message)
        print(status_message)
        
        # Convert current batch to images
        try:
            batch_images = pdf2image.convert_from_path(
                pdf_path, 
                dpi=200,
                first_page=batch_start,
                last_page=batch_end
            )
        except Exception as e:
            error_msg = f"Error converting batch {batch_start}-{batch_end}: {e}"
            ocr_status_queue.put(error_msg)
            rag_status_queue.put(error_msg)
            print(error_msg)
            # Add error placeholders for this batch
            for page_num in range(batch_start, batch_end + 1):
                all_text.append(f"=== Page {page_num} ===\nError processing page: {e}")
            continue
        
        # Process each image in the batch
        for i, image in enumerate(batch_images):
            actual_page_num = batch_start + i
            
            try:
                page_text = process_image_with_memory_management(
                    image, recognition_model, detection_model, converter, device, actual_page_num
                )
                all_text.append(f"=== Page {actual_page_num} ===\n{page_text}")
                
            except Exception as e:
                error_msg = f"Error processing page {actual_page_num}: {e}"
                ocr_status_queue.put(error_msg)
                rag_status_queue.put(error_msg)
                print(error_msg)
                all_text.append(f"=== Page {actual_page_num} ===\n{error_msg}")
        
        # Clear batch images from memory
        del batch_images
        gc.collect()
        
        # Update progress
        progress = min(100, int((batch_end - start_page + 1) / (end_page - start_page + 1) * 100))
        status_message = f"Progress: {progress}% ({batch_end}/{end_page} pages completed)"
        ocr_status_queue.put(status_message)
        rag_status_queue.put(status_message)
        print(status_message)
    
    # Join all text
    output_text = "\n\n" + "\n".join(all_text) + "\n"
    
    # Save to file
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_file)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(output_text)
    
    status_message = f"OCR processing completed! Total pages processed: {len(all_text)}"
    ocr_status_queue.put(status_message)
    rag_status_queue.put(status_message)
    print(status_message)
    
    return output_text

class MultilingualRAG:
    def __init__(self, openai_api_key: str, data_file: str = "output/output.txt", book_id: str = None):
        """Initialize the multilingual RAG system with LangChain and OpenAI"""
        self.openai_api_key = openai_api_key
        self.data_file = data_file
        self.book_id = book_id or os.path.splitext(os.path.basename(data_file))[0]

        # Initialize OpenAI embeddings (multilingual support)
        status_message = "Initializing OpenAI embeddings (text-embedding-3-large)..."
        rag_status_queue.put(status_message)
        print(status_message)

        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-3-large",
            openai_api_key=openai_api_key
        )

        # Initialize OpenAI LLM
        status_message = "Initializing OpenAI LLM (GPT-4)..."
        rag_status_queue.put(status_message)
        print(status_message)

        self.llm = ChatOpenAI(
            temperature=0.2,
            openai_api_key=openai_api_key,
            model_name="gpt-4o",  # or "gpt-4o-mini" for cost efficiency
            max_tokens=2500  # Increased from 1000 to 2500 for detailed responses
        )

        # Initialize components
        self.vector_store = None
        self.documents = []

        # Vector store files - unique per book
        self.vector_store_path = os.path.join(app.config['VECTOR_STORE_FOLDER'], self.book_id)
        os.makedirs(self.vector_store_path, exist_ok=True)

        # Cache table of contents for quick access
        self.table_of_contents = self._extract_table_of_contents()

        # ✨ NEW: Cache book metadata
        self.book_metadata = self._extract_book_metadata()

    
    def _extract_table_of_contents(self) -> str:
        """Extract table of contents from the book for quick reference"""
        try:
            if not os.path.exists(self.data_file):
                return ""

            with open(self.data_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Look for the فہرست (table of contents) page
            if 'فہرست' in content:
                # Extract section with table of contents
                start = content.find('فہرست')
                # Find next page marker or take next 3000 characters
                end = content.find('===', start + 100)
                if end > start:
                    toc = content[start:end]
                else:
                    toc = content[start:start+3000]
                return toc.strip()

            # Alternative: Extract first few pages as summary
            pages = content.split('=== Page')
            if len(pages) > 3:
                return '\n'.join(pages[1:4])  # First 3 pages usually contain intro/TOC

            return ""
        except Exception as e:
            print(f"Error extracting TOC: {e}")
            return ""

    def _extract_book_metadata(self) -> dict:
        """Extract generic book metadata from first few pages"""
        try:
            if not os.path.exists(self.data_file):
                return {}

            with open(self.data_file, 'r', encoding='utf-8') as f:
                # Get first 3 pages worth of content
                content = f.read(5000)

            return {
                "title": self.book_id.replace('_', ' ').title(),
                "sample_content": content[:2000]  # Store sample for context
            }
        except Exception as e:
            print(f"Error extracting metadata: {e}")
            return {}

    def _get_page_content(self, page_num: int) -> str:
        """Get specific page content by page number"""
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            page_marker = f"=== Page {page_num} ==="
            if page_marker in content:
                start = content.find(page_marker)
                end = content.find("=== Page", start + 10)
                if end > start:
                    return content[start:end]
                else:
                    return content[start:start+2000]
            return f"Page {page_num} not found"
        except Exception as e:
            return f"Error retrieving page: {str(e)}"

    def _search_with_expansion(self, query: str, k: int = 20) -> str:
        """Search with query expansion for better retrieval"""
        if not self.vector_store:
            return "Vector store not initialized"
        
        # Perform similarity search
        docs = self.vector_store.similarity_search(query, k=k)
        
        # Format results with metadata
        results = []
        for i, doc in enumerate(docs):
            page_info = doc.metadata.get('page', 'Unknown')
            results.append(f"[Source: Page {page_info}]\n{doc.page_content}")
        
        return "\n\n---\n\n".join(results)

    def load_and_chunk_documents(self) -> List[Document]:
        """Load and chunk documents using LangChain's RecursiveCharacterTextSplitter"""
        status_message = f"Loading documents from {self.data_file}"
        rag_status_queue.put(status_message)
        print(status_message)
        
        if not os.path.exists(self.data_file):
            raise FileNotFoundError(f"Data file {self.data_file} not found!")
        
        with open(self.data_file, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Split by page separators
        pages = content.split('=' * 50)
        documents = []
        
        for i, page_content in enumerate(pages):
            if page_content.strip():
                cleaned_content = re.sub(r'=== Page \d+ ===', '', page_content).strip()
                if cleaned_content:
                    documents.append(Document(
                        page_content=cleaned_content,
                        metadata={"page": i + 1, "source": self.data_file, "book_id": self.book_id}
                    ))
        
        status_message = f"Loaded {len(documents)} pages"
        rag_status_queue.put(status_message)
        print(status_message)
        
        # Chunk using LangChain's splitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ".", "!", "?", ";", ":", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        status_message = f"Created {len(chunks)} chunks"
        rag_status_queue.put(status_message)
        print(status_message)
        
        self.documents = chunks  # Store chunks directly
        return chunks
    
    def create_vector_store(self):
        """Create FAISS vector store using LangChain"""
        status_message = "Creating vector store with OpenAI embeddings..."
        rag_status_queue.put(status_message)
        print(status_message)
        
        if not self.documents:
            self.load_and_chunk_documents()
        
        # Create FAISS vector store directly from documents
        status_message = f"Embedding {len(self.documents)} chunks..."
        rag_status_queue.put(status_message)
        print(status_message)
        
        self.vector_store = FAISS.from_documents(
            documents=self.documents,
            embedding=self.embeddings
        )
        
        # Save vector store
        self.save_vector_store()
        
        status_message = f"Vector store created with {len(self.documents)} vectors"
        rag_status_queue.put(status_message)
        print(status_message)
    
    def save_vector_store(self):
        """Save LangChain FAISS vector store"""
        try:
            self.vector_store.save_local(self.vector_store_path)
            print(f"Vector store saved successfully for book: {self.book_id}!")
        except Exception as e:
            print(f"Error saving vector store: {e}")
            raise

    def load_vector_store(self):
        """Load existing LangChain FAISS vector store"""
        try:
            if not os.path.exists(os.path.join(self.vector_store_path, "index.faiss")):
                print(f"No existing vector store found for book: {self.book_id}. Creating new one...")
                self.create_vector_store()
                return

            print(f"Loading existing vector store for book: {self.book_id}...")
            
            self.vector_store = FAISS.load_local(
                self.vector_store_path,
                self.embeddings,
                allow_dangerous_deserialization=True  # Required for pickle loading
            )
            
            print(f"Vector store loaded successfully for book: {self.book_id}")
            
        except Exception as e:
            print(f"Error loading vector store for book {self.book_id}: {e}")
            print("Recreating vector store...")
            self.create_vector_store()
    
    
    
    
    
    
    def create_comprehensive_prompt(self) -> PromptTemplate:
        """Create an enhanced multilingual prompt with STRICT language matching"""
        template = """You are an expert literary assistant specializing in books, poetry (شاعری), and literature (ادب) in any language.

⚠️ **CRITICAL LANGUAGE MATCHING RULE:**

BEFORE writing your answer, identify the query language:
- Contains Urdu script (ا، ب، پ، ت، etc.) → Respond ONLY in Urdu script
- Contains Roman letters with Urdu words (kia, hai, mein, kitab, etc.) → Respond ONLY in Roman Urdu
- Contains only English words → Respond ONLY in English

**STRICT ENFORCEMENT:**
- If query is "is kitab me kia likha he" → Answer MUST be in Roman Urdu like "Is kitab mein..."
- If query is "کتاب میں کیا لکھا ہے" → Answer MUST be in Urdu script like "اس کتاب میں..."
- If query is "what is in this book" → Answer MUST be in English like "This book contains..."

DO NOT MIX LANGUAGES. DO NOT translate the query language into another script.

---

RETRIEVED CONTEXT FROM THE BOOK:
{context}

USER QUESTION:
{question}

---

**RESPONSE RULES:**

1. **FIRST: Detect Query Language**
   - Urdu script present? → Write answer in Urdu script ONLY
   - Roman letters with Urdu vocabulary? → Write answer in Roman Urdu ONLY
   - Pure English? → Write answer in English ONLY

2. **FOR CONTENT RETRIEVAL REQUESTS** ("show me", "quote", "display", "read"):
   - Look for the requested content in the RETRIEVED CONTEXT above
   - If found, display it with proper formatting
   - Include page numbers from [Page X] markers
   - Preserve original formatting (especially for poetry)
   - Only say "not available" if you genuinely cannot find relevant content

3. **FOR FACTUAL QUESTIONS** ("who is author", "what topics"):
   - Extract information from RETRIEVED CONTEXT
   - Be direct and concise
   - Cite page numbers when available

4. **FOR OVERVIEW QUESTIONS** ("what is this book about"):
   - Synthesize information from context
   - Use table of contents if present
   - Describe themes and content type

5. **WHEN TO SAY "NOT AVAILABLE":**
   - ONLY if the context is empty or completely unrelated
   - ONLY if you searched thoroughly and found nothing relevant
   - NOT if context contains table of contents mentioning the topic
   - NOT if context contains partial information about the request

6. **FOR POETRY:**
   - Preserve line breaks and stanza structure
   - Show complete verses when possible
   - Maintain original Urdu script formatting
   - Include poem title if visible

**FINAL REMINDER:**
Your answer MUST be in the SAME LANGUAGE as the query. Check the query language before writing your response.

ANSWER:"""

        return PromptTemplate(
            template=template,
            input_variables=["context", "question"]
        )

    def answer_query(self, query: str) -> str:
        """Answer a query using enhanced RAG with comprehensive prompt"""
        if not self.vector_store:
            return "Error: Vector store not initialized."

        try:
            # Determine K based on query complexity
            query_lower = query.lower()
            broad_indicators = ["about", "کے بارے", "topics", "موضوعات", "overview"]
            
            k_value = RETRIEVAL_K + 15 if any(ind in query_lower for ind in broad_indicators) else RETRIEVAL_K
            
            # Create retriever with adaptive K
            retriever = self.vector_store.as_retriever(
                search_kwargs={"k": k_value}
            )

            # Get relevant documents (updated for LangChain v0.1+)
            docs = retriever.invoke(query)
            
            # Format context with page numbers
            context = "\n\n".join([
                f"[Page {doc.metadata.get('page', '?')}]: {doc.page_content}"
                for doc in docs
            ])
            
            # Create chain with enhanced prompt (modern LangChain LCEL approach)
            prompt = self.create_comprehensive_prompt()
            chain = prompt | self.llm | StrOutputParser()
            
            # Generate response
            answer = chain.invoke({
                "context": context,
                "question": query
            })

            return answer.strip()

        except Exception as e:
            return f"Error generating response: {str(e)}"

class EnhancedRAGWithAgent(MultilingualRAG):
    """Enhanced RAG system with LangGraph ReAct agent for complex queries"""
    
    def __init__(self, openai_api_key: str, data_file: str = "output/output.txt", book_id: str = None):
        """Initialize enhanced RAG with ReAct agent capabilities"""
        super().__init__(openai_api_key, data_file, book_id)
        self.agent = None
        self._initialize_agent()
    
    def _initialize_agent(self):
        """Initialize ReAct agent with vector search tools"""
        try:
            if not self.vector_store:
                print(f"Vector store not loaded yet for book {self.book_id}, agent will be initialized after vector store load")
                return

            # Define tools for the agent
            tools = [
                # ✨ NEW: Add relevance check tool as FIRST tool
                self._create_relevance_check_tool(),

                Tool(
                    name="search_book_content",
                    func=lambda query: self._search_with_expansion(query, k=25),
                    description="""Search for information in the book using semantic similarity.
                    Use this for finding specific content, poems, topics, or themes.
                    Input should be a search query in any language (English, Urdu, or Roman Urdu).
                    Returns relevant text passages with page numbers."""
                ),
                Tool(
                    name="get_table_of_contents",
                    func=lambda _: self.table_of_contents if self.table_of_contents else "Table of contents not found",
                    description="""Retrieve the complete table of contents (فہرست) of the book.
                    Use this when user asks about book structure, topics list, or 'what is in this book'.
                    No input required - just call this tool.
                    Returns the formatted table of contents."""
                ),
                Tool(
                    name="get_specific_page",
                    func=lambda page_str: self._get_page_content(int(page_str)),
                    description="""Retrieve content from a specific page number.
                    Use this when you need to see exact page content or when search results reference a specific page.
                    Input should be a page number (integer as string).
                    Returns the full content of that page."""
                ),
                Tool(
                    name="broad_context_search",
                    func=lambda query: self._search_with_expansion(query, k=40),
                    description="""Perform a broader search retrieving more context from the book.
                    Use this for overview questions, thematic analysis, or when you need comprehensive understanding.
                    Input should be a search query describing the topic or theme.
                    Returns a larger set of relevant passages (40 chunks)."""
                )
            ]
            
            # Create system prompt for agent
            self.system_message = """You are an expert literary assistant for books in any language.

**CRITICAL WORKFLOW:**

STEP 1 - Relevance Check (USE SPARINGLY):
- ONLY use 'check_query_relevance' tool if question seems OBVIOUSLY off-topic
  Examples: cooking recipes, programming code, math problems, weather, news
- DO NOT use for normal book questions like:
  * "What is this book about?"
  * "Show me a poem/chapter/quote"
  * "Tell me about [topic mentioned in book]"
  * "Who is the author?"
  * Any question that COULD be about book content

STEP 2 - If Check Returns "NOT RELEVANT":
- Immediately inform user politely:
  "I apologize, but this question is not covered in this book. Please ask questions related to the book's content."
- DO NOT attempt to answer from your general knowledge
- DO NOT search the book

STEP 3 - If Check Returns "RELEVANT" OR you didn't check:
- Proceed normally with your tools
- Search book content
- Provide comprehensive answer from book

**TOOL USAGE STRATEGY:**

For "What is this book about?" questions:
1. get_table_of_contents - See structure
2. broad_context_search - Get representative content
3. Synthesize comprehensive overview

For "Show me [content]" requests:
1. search_book_content - Find relevant content
2. get_specific_page (if needed) - Get full content
3. Display actual text from book

For specific factual questions:
1. search_book_content - Targeted search
2. get_specific_page (if needed) - Verify details

**CRITICAL LANGUAGE MATCHING:**

BEFORE responding, detect the query language:
1. Query contains Urdu script (ا، ب، پ) → Respond ONLY in Urdu script
2. Query contains Roman letters with Urdu words (kia, hai, mein, kitab) → Respond ONLY in Roman Urdu
3. Query is pure English → Respond ONLY in English

Examples:
- Query: "is kitab me kia likha he" → Answer in Roman Urdu: "Is kitab mein..."
- Query: "کتاب میں کیا ہے" → Answer in Urdu script: "اس کتاب میں..."
- Query: "what is in this book" → Answer in English: "This book contains..."

NEVER mix languages. NEVER translate query language into different script.

**CONTENT POLICY:**
- Answer ONLY from book content
- NEVER use general knowledge if question unrelated to book
- If book doesn't contain info, say so clearly
- Quote actual text when possible with page numbers

**RESPONSE QUALITY:**
- Be comprehensive and detailed
- Include page numbers when citing
- Maintain respectful tone
- Understand user intent beyond literal words

Remember: Be helpful and generous with relevance. Only reject clearly off-topic questions."""
            
            # Create the ReAct agent (updated for LangGraph V1.0+)
            self.agent = create_react_agent(
                model=self.llm,
                tools=tools
            )
            
            print(f"✓ ReAct agent initialized successfully for book: {self.book_id}")
            
        except Exception as e:
            print(f"❌ Error initializing agent for book {self.book_id}: {e}")
            self.agent = None
    
    def answer_with_agent(self, query: str) -> str:
        """Answer query using ReAct agent for multi-step reasoning"""
        if not self.agent:
            print("Agent not initialized, falling back to standard RAG")
            return self.answer_query_enhanced(query)
        
        try:
            # Invoke agent with the query and system message
            result = self.agent.invoke({
                "messages": [
                    SystemMessage(content=self.system_message),
                    ("user", query)
                ]
            })
            
            # Extract final answer from agent response
            if result and "messages" in result:
                final_message = result["messages"][-1]
                if hasattr(final_message, 'content'):
                    return final_message.content
                else:
                    return str(final_message)
            
            return str(result)
            
        except Exception as e:
            print(f"Error in agent execution: {e}")
            # Fallback to standard RAG
            return self.answer_query_enhanced(query)
    
    def answer_query_enhanced(self, query: str) -> str:
        """Enhanced answer method with adaptive retrieval and relevance checking"""
        if not self.vector_store:
            return "Error: Vector store not initialized."

        try:
            # Classify query type for adaptive retrieval
            query_type = self._classify_query(query)

            # Adaptive K value based on query type
            if query_type == "broad":
                k_value = RETRIEVAL_K + 25
            elif query_type == "content":
                k_value = RETRIEVAL_K + 30  # Increased from +10 to +30 for better content retrieval
            else:
                k_value = RETRIEVAL_K

            # Create retriever with adaptive K
            retriever = self.vector_store.as_retriever(
                search_kwargs={"k": k_value}
            )

            # Retrieve context documents
            context_docs = retriever.invoke(query)

            if query_type == "broad" and self.table_of_contents:
                toc_doc = Document(
                    page_content=f"TABLE OF CONTENTS (فہرست):\n{self.table_of_contents}",
                    metadata={"source": "table_of_contents", "page": 0}
                )
                context_docs.insert(0, toc_doc)

            # Format context with page numbers
            context = "\n\n".join([
                f"[Page {doc.metadata.get('page', '?')}]: {doc.page_content}"
                for doc in context_docs[:50]
            ])

            # ✨ LANGUAGE DETECTION: Detect query language
            detected_lang = detect_query_language(query)
            language_instruction = {
                'urdu_script': 'You MUST respond in Urdu script (اردو رسم الخط) ONLY.',
                'roman_urdu': 'You MUST respond in Roman Urdu (English letters for Urdu words) ONLY.',
                'english': 'You MUST respond in English ONLY.'
            }

            # Add language instruction to query
            enhanced_query = f"{query}\n\n[INSTRUCTION: {language_instruction[detected_lang]}]"

            # ✨ NEW: Check context relevance before generating answer
            is_relevant, reason = self._check_context_relevance(query, context)

            if not is_relevant:
                # Get book name for personalized message
                book_name = self.book_metadata.get('title', self.book_id.replace('_', ' ').title())

                # Return in detected language
                if detected_lang == 'urdu_script':
                    return f"""معذرت، یہ سوال اس کتاب کے مواد سے متعلق نہیں ہے۔

📚 **کتاب:** {book_name}

براہ کرم کتاب کے موضوع سے متعلق سوالات پوچھیں۔

**وجہ:** {reason}"""
                elif detected_lang == 'roman_urdu':
                    return f"""Maazrat, yeh sawal is kitab ke mawad se mutaliq nahi hai.

📚 **Kitab:** {book_name}

Barae meherbani kitab ke mauzu se mutaliq sawalat poochein.

**Wajah:** {reason}"""
                else:
                    return f"""I apologize, but this question is not related to the content of this book.

📚 **Book:** {book_name}

Please ask questions related to the book's topics.

**Reason:** {reason}"""

            # Context is relevant - proceed with answer generation
            prompt = self.create_comprehensive_prompt()
            chain = prompt | self.llm | StrOutputParser()
            response = chain.invoke({
                "context": context,
                "question": enhanced_query  # Use enhanced query with language instruction
            })

            return response.strip()

        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def _classify_query(self, query: str) -> str:
        """Classify query type for adaptive retrieval strategy"""
        query_lower = query.lower()

        # Broad/overview keywords
        broad_keywords = [
            "about", "overview", "summary", "topics", "what is this book",
            "کے بارے میں", "کس بارے میں", "خلاصہ", "موضوعات",
            "ke bare mein", "kis bare mein", "is kitab"
        ]

        # Content retrieval keywords
        content_keywords = [
            "show", "display", "write", "poem", "poetry", "excerpt",
            "دکھائیں", "لکھیں", "نظم", "شعر", "غزل",
            "dikhao", "likho", "nazm", "shair"
        ]

        if any(kw in query_lower for kw in broad_keywords):
            return "broad"
        elif any(kw in query_lower for kw in content_keywords):
            return "content"
        else:
            return "specific"

    def _check_context_relevance(self, query: str, context: str) -> tuple[bool, str]:
        """
        Intelligent relevance checker using LLM reasoning.
        Returns: (is_relevant: bool, explanation: str)
        """

        # Use more context for better judgment
        expanded_context = context[:3500]  # Increased from 1500 to 3500

        # Get book title for context
        book_title = self.book_metadata.get('title', self.book_id.replace('_', ' ').title())

        relevance_prompt = f"""You are an intelligent relevance checker for a book Q&A system.

BOOK TITLE: {book_title}

USER QUESTION: {query}

RETRIEVED CONTEXT (sample from book):
{expanded_context}

YOUR TASK: Determine if this question can be answered using content from this book.

REASONING GUIDELINES:

✅ **Answer YES if:**
- Question asks ABOUT the book itself (author, topics, summary, structure)
- Question asks to RETRIEVE content FROM the book (show, quote, tell me, display, read)
- Question asks about concepts/topics that COULD BE in any book (even if this specific sample doesn't show it)
- Question is a meta-question about book navigation or contents
- When uncertain, lean towards YES (let the main system handle it)

❌ **Answer NO ONLY if:**
- Question is about a topic that is OBVIOUSLY COMPLETELY UNRELATED to any book content
  Examples: "How to make cheese?", "Write Python code", "Calculate 2+2", "Today's weather"
- Question asks for real-time information (news, current events, live data)
- Question asks for technical operations (coding, calculations, system operations)

CRITICAL UNDERSTANDING:
- Table of contents/index pages are PART of book content - don't reject questions about listed topics
- Sample context may not contain full answer, but if topic is mentioned → it's RELEVANT
- Content retrieval requests ("show me X") are ALWAYS relevant - the book might contain it
- Be GENEROUS with YES - only reject obviously off-topic questions

EXAMPLES:

Example 1:
Question: "Quote a poem from this book"
Context: [Table of contents with poem titles]
Analysis: User wants content from book. TOC shows poems exist.
Answer: YES - Content retrieval request for book content

Example 2:
Question: "How to make cheese from milk?"
Context: [Islamic philosophy text]
Analysis: Cheese-making is unrelated to book topic
Answer: NO - Question about cooking, book is about philosophy

Example 3:
Question: "What topics are covered in this book?"
Context: [Any book content]
Analysis: Meta-question about book structure
Answer: YES - Valid question about book itself

Example 4:
Question: "Tell me about the author"
Context: [Book pages]
Analysis: Asking about book's author
Answer: YES - Book metadata question

Example 5:
Question: "What is in this context?"
Context: [Book pages]
Analysis: Asking about book content
Answer: YES - Direct question about book content

Respond in this EXACT format:
RELEVANCE: [YES or NO]
REASON: [One clear sentence explaining your decision]

Now evaluate:"""

        try:
            response = self.llm.invoke(relevance_prompt)
            response_text = response.content if hasattr(response, 'content') else str(response)

            # Parse response - be flexible with formatting
            response_upper = response_text.upper()
            is_relevant = "RELEVANCE: YES" in response_upper or "RELEVANCE:YES" in response_upper

            # Extract reason
            reason = "No specific reason provided"
            if "REASON:" in response_text:
                reason_part = response_text.split("REASON:")[1].strip()
                reason = reason_part.split("\n")[0].strip()

            # Log for debugging
            print(f"🔍 Relevance Check: Query='{query[:50]}...' | Result={is_relevant} | Reason={reason}")

            return is_relevant, reason

        except Exception as e:
            print(f"⚠️ Error in relevance check: {e}")
            # IMPORTANT: Default to TRUE (allow the query) if check fails
            return True, "Relevance check failed - proceeding to answer (fail-safe mode)"

    def _create_relevance_check_tool(self):
        """Create a tool for the agent to check query relevance"""
        def check_relevance(query: str) -> str:
            """
            Check if a query is relevant to the book content.
            Use this ONLY when you suspect the question might be off-topic.
            """
            # Get a good sample of book content
            sample_docs = self.vector_store.similarity_search(query, k=10)
            sample_context = "\n".join([doc.page_content[:500] for doc in sample_docs])

            is_relevant, reason = self._check_context_relevance(query, sample_context)

            if is_relevant:
                return f"✅ RELEVANT: {reason}\nProceed with searching and answering the question."
            else:
                return f"❌ NOT RELEVANT: {reason}\nPolitely inform the user this topic is not covered in this book."

        return Tool(
            name="check_query_relevance",
            func=check_relevance,
            description="""Check if a user's question is relevant to the book content.

**When to use this tool:**
- Question seems suspicious or off-topic (e.g., asks about cooking, programming, math)
- You're uncertain if the question relates to book subject matter
- Question asks for real-time info or technical operations

**When NOT to use:**
- Questions clearly about the book (author, topics, summary)
- Content retrieval requests (show me, quote, tell me about)
- Any question that could reasonably be answered from book content

Input: The user's question (string)
Output: Whether question is relevant with reasoning"""
        )
    
    def load_vector_store(self):
        """Override to initialize agent after vector store loads"""
        super().load_vector_store()
        # Initialize agent after vector store is ready
        if not self.agent:
            self._initialize_agent()
    
    def create_vector_store(self):
        """Override to initialize agent after vector store creation"""
        super().create_vector_store()
        # Initialize agent after vector store is created
        if not self.agent:
            self._initialize_agent()

@app.route('/')
def index():
    """Render the main page"""
    return render_template('frontend1.html')

@app.route('/upload_and_ingest', methods=['POST'])
def upload_and_ingest():
    """Handle PDF upload and RAG configuration in one endpoint"""
    # Clear status queues before starting new operation
    clear_status_queues()

    if 'pdf_file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['pdf_file']

    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and file.filename.lower().endswith('.pdf'):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Get page range
        start_page = int(request.form.get('start_page', 1))
        end_page = int(request.form.get('end_page', 10))

        try:
            # Get book filename for unique ID
            book_filename = os.path.basename(filepath)
            book_name = os.path.splitext(book_filename)[0]

            # Check if book with same name already exists
            if check_duplicate_book(book_name):
                return jsonify({
                    'error': f'A book named "{book_name}" already exists in the library. Please rename your file and try again.'
                }), 400

            book_id = book_name  # Use filename as book ID

            # Use the new batch processing function
            output_text = process_pdf_batch(filepath, start_page, end_page)

            if output_text is None:
                return jsonify({'error': 'Failed to process PDF'}), 500

            # Create output file with book-specific name
            book_output_file = f"output/{book_id}.txt"
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{book_id}.txt")
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(output_text)

            # Initialize RAG system with OpenAI
            global book_library
            load_dotenv()
            openai_api_key = os.getenv('OPENAI_API_KEY')

            if not openai_api_key:
                return jsonify({'error': 'OpenAI API key not found'}), 500

            # Create ENHANCED RAG system with ReAct agent for this specific book
            book_rag_system = EnhancedRAGWithAgent(openai_api_key, book_output_file, book_id)

            # Create vector store for this book
            book_rag_system.create_vector_store()

            # Add to book library
            book_library[book_id] = {
                'name': book_name,
                'filename': book_filename,
                'rag_system': book_rag_system,
                'output_file': book_output_file,
                'created_at': os.path.getctime(filepath)
            }

            # Save book library to file
            save_book_library()

            return jsonify({
                'success': True,
                'message': f'Book successfully uploaded and ingested: {book_name}',
                'book_id': book_id,
                'book_name': book_name,
                'total_books': len(book_library)
            })
        except Exception as e:
            return jsonify({'error': str(e)}), 500

    return jsonify({'error': 'Invalid file format. Please upload a PDF file.'}), 400


@app.route('/delete_book', methods=['POST'])
def delete_book():
    """Delete a book from the library and its vector database"""
    try:
        data = request.json
        book_id = data.get('book_id')

        if not book_id:
            return jsonify({'error': 'No book ID provided'}), 400

        global book_library, current_selected_book

        if book_id not in book_library:
            return jsonify({'error': 'Book not found in library'}), 404

        book_info = book_library[book_id]
        book_name = book_info['name']

        print(f"Deleting book: {book_id} - {book_name}")

        # Remove the book from library
        del book_library[book_id]

        # Clear current selection if this book was selected
        if current_selected_book == book_id:
            current_selected_book = None

        # Remove vector store files
        vector_store_path = os.path.join(app.config['VECTOR_STORE_FOLDER'], book_id)
        if os.path.exists(vector_store_path):
            print(f"Removing vector store directory: {vector_store_path}")
            import shutil
            shutil.rmtree(vector_store_path)
            print("Vector store directory removed successfully")

        # Remove output text file
        output_file = book_info['output_file']
        if os.path.exists(output_file):
            print(f"Removing output file: {output_file}")
            os.remove(output_file)
            print("Output file removed successfully")

        # Save updated book library
        save_book_library()
        print(f"Book library saved. Remaining books: {len(book_library)}")

        return jsonify({
            'success': True,
            'message': f'Book "{book_name}" deleted successfully',
            'total_books': len(book_library)
        })

    except Exception as e:
        print(f"Error deleting book: {e}")
        return jsonify({'error': f'Error deleting book: {str(e)}'}), 500

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat queries with selected book - Enhanced with agent mode"""
    data = request.json
    query = data.get('query')
    selected_book_id = data.get('book_id')
    use_agent = data.get('use_agent', True)  # Default to agent mode for better results

    if not query:
        return jsonify({'error': 'No query provided'}), 400

    global book_library, current_selected_book
    if not book_library:
        return jsonify({'error': 'No books in library. Please configure RAG first.'}), 400

    # Use selected book or current selected book
    book_id = selected_book_id or current_selected_book
    if not book_id or book_id not in book_library:
        return jsonify({'error': 'No book selected or invalid book ID'}), 400

    try:
        rag_system = book_library[book_id]['rag_system']

        # Use agent mode for complex queries, enhanced RAG for simple ones
        if use_agent and isinstance(rag_system, EnhancedRAGWithAgent):
            # Determine if query benefits from agent
            complex_indicators = ["about", "کے بارے", "all", "تمام", "show me", "مجھے"]
            is_complex = any(ind in query.lower() for ind in complex_indicators)

            if is_complex:
                response = rag_system.answer_with_agent(query)
            else:
                response = rag_system.answer_query_enhanced(query)
        else:
            # Fallback to standard enhanced query
            if hasattr(rag_system, 'answer_query_enhanced'):
                response = rag_system.answer_query_enhanced(query)
            else:
                response = rag_system.answer_query(query)

        return jsonify({
            'success': True,
            'response': response,
            'book_name': book_library[book_id]['name']
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/chat_stream', methods=['POST'])
def chat_stream():
    """Handle chat queries with streaming response"""
    from flask import Response, stream_with_context
    import time

    data = request.json
    query = data.get('query')
    selected_book_id = data.get('book_id')
    use_agent = data.get('use_agent', True)

    if not query:
        def error_gen():
            yield "data: [ERROR] No query provided\n\n"
        return Response(stream_with_context(error_gen()), mimetype='text/event-stream')

    global book_library, current_selected_book
    if not book_library:
        def error_gen():
            yield "data: [ERROR] No books in library. Please configure RAG first.\n\n"
        return Response(stream_with_context(error_gen()), mimetype='text/event-stream')

    # Use selected book or current selected book
    book_id = selected_book_id or current_selected_book
    if not book_id or book_id not in book_library:
        def error_gen():
            yield "data: [ERROR] No book selected or invalid book ID\n\n"
        return Response(stream_with_context(error_gen()), mimetype='text/event-stream')

    def generate():
        try:
            rag_system = book_library[book_id]['rag_system']

            # Get response
            if use_agent and isinstance(rag_system, EnhancedRAGWithAgent):
                complex_indicators = ["about", "کے بارے", "all", "تمام", "show me", "مجھے"]
                is_complex = any(ind in query.lower() for ind in complex_indicators)

                if is_complex:
                    response = rag_system.answer_with_agent(query)
                else:
                    response = rag_system.answer_query_enhanced(query)
            else:
                if hasattr(rag_system, 'answer_query_enhanced'):
                    response = rag_system.answer_query_enhanced(query)
                else:
                    response = rag_system.answer_query(query)

            # Stream word by word
            words = response.split()
            for i, word in enumerate(words):
                # Send word with space
                yield f"data: {word} \n\n"
                time.sleep(0.05)  # 50ms delay between words

            # Send completion signal
            yield "data: [DONE]\n\n"

        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"

    return Response(stream_with_context(generate()), mimetype='text/event-stream')

@app.route('/get_books', methods=['GET'])
def get_books():
    """Get list of all books in the library"""
    global book_library
    books = []
    for book_id, book_info in book_library.items():
        books.append({
            'id': book_id,
            'name': book_info['name'],
            'filename': book_info['filename'],
            'created_at': book_info['created_at']
        })

    # Sort by creation time (newest first)
    books.sort(key=lambda x: x['created_at'], reverse=True)

    return jsonify({
        'success': True,
        'books': books,
        'total_books': len(books)
    })

@app.route('/select_book', methods=['POST'])
def select_book():
    """Select a book for chatting"""
    data = request.json
    book_id = data.get('book_id')

    global book_library, current_selected_book
    if not book_id or book_id not in book_library:
        return jsonify({'error': 'Invalid book ID'}), 400

    current_selected_book = book_id

    return jsonify({
        'success': True,
        'message': f'Selected book: {book_library[book_id]["name"]}',
        'book_name': book_library[book_id]['name']
    })


@app.route('/get_ocr_status', methods=['GET'])
def get_ocr_status():
    """Get OCR status updates"""
    status_messages = []
    while not ocr_status_queue.empty():
        status_messages.append(ocr_status_queue.get())
    
    return jsonify({
        'status_messages': status_messages,
        'has_updates': len(status_messages) > 0
    })

@app.route('/get_rag_status', methods=['GET'])
def get_rag_status():
    """Get RAG status updates"""
    status_messages = []
    while not rag_status_queue.empty():
        status_messages.append(rag_status_queue.get())
    
    return jsonify({
        'status_messages': status_messages,
        'has_updates': len(status_messages) > 0
    })

@app.route('/get_combined_status', methods=['GET'])
def get_combined_status():
    """Get both OCR and RAG status updates for the RAG configuration process"""
    ocr_messages = []
    rag_messages = []
    
    while not ocr_status_queue.empty():
        ocr_messages.append(ocr_status_queue.get())
    
    while not rag_status_queue.empty():
        rag_messages.append(rag_status_queue.get())
    
    return jsonify({
        'ocr_status_messages': ocr_messages,
        'rag_status_messages': rag_messages,
        'has_updates': len(ocr_messages) > 0 or len(rag_messages) > 0
    })

@app.route('/get_config', methods=['GET'])
def get_config():
    """Get current RAG configuration"""
    return jsonify({
        'retrieval_k': RETRIEVAL_K,
        'chunk_size': CHUNK_SIZE,
        'chunk_overlap': CHUNK_OVERLAP,
        'temperature': 0.2
    })

def save_book_library():
    """Save book library to JSON file"""
    try:
        library_data = {}
        for book_id, book_info in book_library.items():
            # Convert RAG system to serializable format (exclude non-serializable objects)
            library_data[book_id] = {
                'name': book_info['name'],
                'filename': book_info['filename'],
                'output_file': book_info['output_file'],
                'created_at': book_info['created_at']
            }

        with open(book_library_file, 'w', encoding='utf-8') as f:
            json.dump(library_data, f, indent=2)
        
        print(f"✓ Book library saved: {len(library_data)} books")
    except Exception as e:
        print(f"❌ Error saving book library: {e}")

def load_book_library():
    """Load book library from JSON file"""
    global book_library
    try:
        if os.path.exists(book_library_file):
            with open(book_library_file, 'r', encoding='utf-8') as f:
                library_data = json.load(f)

            print(f"Loading {len(library_data)} books from library...")

            # Pre-load shared embedding model before loading books

            # Reinitialize RAG systems for loaded books
            load_dotenv()
            openai_api_key = os.getenv('OPENAI_API_KEY')

            if not openai_api_key:
                print("⚠️ Warning: OpenAI API key not found")
                return

            for book_id, book_info in library_data.items():
                try:
                    # Create output file path if it doesn't exist
                    output_file = book_info.get('output_file', f"output/{book_id}.txt")

                    # Create ENHANCED RAG system with ReAct agent for this book
                    print(f"Initializing Enhanced RAG system with agent for book: {book_id}")
                    book_rag_system = EnhancedRAGWithAgent(openai_api_key, output_file, book_id)

                    # Load existing vector store if it exists
                    if os.path.exists(os.path.join(book_rag_system.vector_store_path, "index.faiss")):
                        print(f"Loading vector store for book: {book_id}")
                        book_rag_system.load_vector_store()
                        print(f"✓ Successfully loaded vector store for book: {book_id}")
                    else:
                        print(f"⚠️ Vector store not found for book {book_id}, will be created when needed")

                    # Add to book library
                    book_library[book_id] = {
                        'name': book_info['name'],
                        'filename': book_info['filename'],
                        'rag_system': book_rag_system,
                        'output_file': output_file,
                        'created_at': book_info.get('created_at', 0)
                    }
                    print(f"✓ Successfully loaded book: {book_id}")
                except Exception as e:
                    print(f"❌ Error loading book {book_id}: {e}")
                    # Continue loading other books even if one fails
                    continue
            
            print(f"✓ Loaded {len(book_library)} books successfully")
        else:
            print("ℹ️ No existing book library file found, starting fresh")
    except Exception as e:
        print(f"❌ Error loading book library: {e}")

def check_duplicate_book(book_name):
    """Check if a book with the same name already exists"""
    for book_id, book_info in book_library.items():
        if book_info['name'] == book_name:
            return True
    return False

if __name__ == '__main__':
    print("\n" + "="*80)
    print("URDU OCR RAG SYSTEM")
    print("="*80)
    print(f"Configuration:")
    print(f"  - Retrieval K: {RETRIEVAL_K}")
    print(f"  - Chunk Size: {CHUNK_SIZE}")
    print(f"  - Chunk Overlap: {CHUNK_OVERLAP}")
    print("="*80 + "\n")
    
    # Load book library on startup
    load_book_library()
    # Load models on startup
    setup_models()
    
    print("\n" + "="*80)
    print("Starting Flask server...")
    print("="*80 + "\n")
    
    app.run(host="0.0.0.0", port=5001, debug=True)