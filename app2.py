import streamlit as st
import chromadb
import re
import os
import logging
import json
from typing import Optional, List, Dict
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import ollama
import openai
from groq import Groq
from datetime import datetime
import uuid
from tenacity import retry, stop_after_attempt, wait_fixed
import time

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("test_case_generator.log", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)

# Streamlit page configuration
st.set_page_config(
    page_title="Java Test Case Generator",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROK_API_TOKEN = os.getenv("GROK_API_TOKEN")

# Constants
CHROMA_PERSIST_DIR = "chroma_db_ollama"
CHROMA_COLLECTION_NAME = "code_embeddings"
USERS_FILE = "users.json"
FUNCTION_PATTERNS = {
    "java": r"(public|private|protected)?\s*(static)?\s*\w+\s+(\w+)\s*\((.*?)\)\s*(throws\s+\w+\s*)?{"
}
CLASS_PATTERN = r"(public|private|protected)?\s*class\s+(\w+)\s*(extends\s+\w+\s*)?(implements\s+[\w,\s]+)?\s*{"


# Initialize users file if it doesn't exist
def initialize_users_file():
    """Initialize users.json with a default admin user if it doesn't exist."""
    if not os.path.exists(USERS_FILE):
        default_users = {
            "users": [
                {
                    "username": "admin",
                    "password": "admin123",
                    "role": "admin"
                }
            ]
        }
        try:
            with open(USERS_FILE, "w", encoding="utf-8") as f:
                json.dump(default_users, f, indent=2)
            logger.info(f"Created {USERS_FILE} with default admin user")
        except Exception as e:
            logger.error(f"Failed to create {USERS_FILE}: {str(e)}")


# Authentication function
def authenticate_user(username: str, password: str) -> Optional[Dict]:
    """Authenticate user against users.json and return user info."""
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        users = data.get("users", [])
        for user in users:
            if user["username"] == username and user["password"] == password:
                logger.info(f"User {username} authenticated successfully")
                return user
        logger.warning(f"Authentication failed for user {username}")
        return None
    except Exception as e:
        logger.error(f"Authentication error: {str(e)}")
        return None


# Register new user
def register_user(username: str, password: str) -> bool:
    """Register a new user in users.json."""
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        users = data.get("users", [])

        # Check if username exists
        if any(user["username"] == username for user in users):
            logger.warning(f"Registration failed: Username {username} already exists")
            return False

        # Add new user
        users.append({
            "username": username,
            "password": password,
            "role": "user"
        })
        data["users"] = users

        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info(f"User {username} registered successfully")
        return True
    except Exception as e:
        logger.error(f"Registration error: {str(e)}")
        return False


# Login page with registration
def login_page():
    """Render the login page with registration option and application title."""
    st.markdown("""
        <style>
        .login-container h1 {
            text-align: center;
            color: #1e293b;
            font-size: 2.5rem;
            font-weight: 700;
            margin-bottom: 1.5rem;
        }
        .login-container .stTextInput > div > div > input {
            border: 2px solid #e2e8f0;
            border-radius: 0.5rem;
            padding: 0.75rem;
        }
        .login-container .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
            color: white;
            border: none;
            padding: 0.75rem;
            border-radius: 0.5rem;
            font-weight: 600;
        }
        </style>
    """, unsafe_allow_html=True)

    st.markdown('<div class="login-container">', unsafe_allow_html=True)
    st.markdown('<h1>Welcome</h1>', unsafe_allow_html=True)
    
    # Tabs for Login and Register
    login_tab, register_tab = st.tabs(["Login", "Register"])
    
    with login_tab:
        st.markdown('<h2>Login</h2>', unsafe_allow_html=True)
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")

        if st.button("Login", key="login_button"):
            if username and password:
                user = authenticate_user(username, password)
                if user:
                    st.session_state['authenticated'] = True
                    st.session_state['username'] = username
                    st.session_state['role'] = user.get('role', 'user')
                    st.success(f"Welcome, {username}!")
                    st.rerun()
                else:
                    st.error("Invalid username or password")
            else:
                st.warning("Please enter both username and password")

    with register_tab:
        st.markdown('<h2>Register New Account</h2>', unsafe_allow_html=True)
        new_username = st.text_input("New Username", key="register_username")
        new_password = st.text_input("New Password", type="password", key="register_password")
        confirm_password = st.text_input("Confirm Password", type="password", key="confirm_password")

        if st.button("Register", key="register_button"):
            if new_username and new_password and confirm_password:
                if new_password == confirm_password:
                    if register_user(new_username, new_password):
                        st.success("Registration successful! Please login.")
                    else:
                        st.error("Username already exists")
                else:
                    st.error("Passwords do not match")
            else:
                st.warning("Please fill in all fields")

    st.markdown('</div>', unsafe_allow_html=True)


# Enhanced Modern CSS
def load_custom_css():
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap');
        :root {
            --primary: #6366f1;
            --primary-dark: #4f46e5;
            --primary-light: #818cf8;
            --secondary: #f59e0b;
            --success: #10b981;
            --danger: #ef4444;
            --warning: #f59e0b;
            --info: #3b82f6;
            --dark: #1e293b;
            --light: #f8fafc;
            --gray: #64748b;
            --gray-light: #e2e8f0;
            --gray-dark: #475569;
            --gradient-primary: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
            --gradient-secondary: linear-gradient(135deg, #f59e0b 0%, #f97316 100%);
            --gradient-success: linear-gradient(135deg, #10b981 0%, #14b8a6 100%);
            --gradient-danger: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
            --gradient-dark: linear-gradient(135deg, #1e293b 0%, #334155 100%);
            --shadow-sm: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
            --shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            --shadow-lg: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
            --shadow-xl: 0 20px 25px -5px rgba(0, 0, 0, 0.1), 0 10px 10px -5px rgba(0, 0, 0, 0.04);
            --radius: 0.75rem;
            --radius-lg: 1rem;
            --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        * {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        code, .stCode {
            font-family: 'JetBrains Mono', monospace !important;
        }

        .stApp {
            background: linear-gradient(to bottom right, #f8fafc, #e2e8f0);
        }

        .main .block-container {
            padding: 2rem;
            max-width: 1600px;
            margin: 0 auto;
        }

        .hero-header {
            background: var(--gradient-primary);
            border-radius: var(--radius-lg);
            padding: 3rem;
            margin-bottom: 2rem;
            box-shadow: var(--shadow-xl);
            position: relative;
            overflow: hidden;
        }

        .hero-header::before {
            content: '';
            position: absolute;
            top: -50%;
            right: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
            animation: pulse 4s ease-in-out infinite;
        }

        .hero-header h1 {
            color: white;
            font-size: 3rem;
            font-weight: 800;
            margin: 0 0 1rem 0;
            position: relative;
            z-index: 1;
            letter-spacing: -0.025em;
        }

        .hero-header p {
            color: rgba(255, 255, 255, 0.9);
            font-size: 1.25rem;
            margin: 0;
            position: relative;
            z-index: 1;
            font-weight: 500;
        }

        .hero-stats {
            display: flex;
            gap: 2rem;
            margin-top: 2rem;
            position: relative;
            z-index: 1;
        }

        .hero-stat {
            background: rgba(255, 255, 255, 0.2);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255, 255, 255, 0.3);
            padding: 1rem 1.5rem;
            border-radius: var(--radius);
            transition: var(--transition);
        }

        .hero-stat:hover {
            background: rgba(255, 255, 255, 0.3);
            transform: translateY(-2px);
        }

        .hero-stat-value {
            color: white;
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
        }

        .hero-stat-label {
            color: rgba(255, 255, 255, 0.9);
            font-size: 0.875rem;
            margin: 0;
            font-weight: 500;
        }

        .card {
            background: white;
            border-radius: var(--radius-lg);
            padding: 2rem;
            box-shadow: var(--shadow);
            border: 1px solid var(--gray-light);
            transition: var(--transition);
            margin-bottom: 1.5rem;
        }

        .card:hover {
            box-shadow: var(--shadow-lg);
            transform: translateY(-2px);
            border-color: var(--primary-light);
        }

        .card-header {
            display: flex;
            align-items: center;
            gap: 1rem;
            margin-bottom: 1.5rem;
        }

        .card-icon {
            width: 48px;
            height: 48px;
            background: var(--gradient-primary);
            border-radius: var(--radius);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.5rem;
            color: white;
            box-shadow: var(--shadow);
        }

        .card-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: var(--dark);
            margin: 0;
        }

        .card-subtitle {
            font-size: 0.875rem;
            color: var(--gray);
            margin: 0;
        }

        .stButton > button {
            background: var(--gradient-primary);
            color: white;
            border: none;
            padding: 0.75rem 1.5rem;
            border-radius: var(--radius);
            font-weight: 600;
            font-size: 0.875rem;
            transition: var(--transition);
            box-shadow: var(--shadow);
            text-transform: none;
            letter-spacing: 0.025em;
            position: relative;
            overflow: hidden;
        }

        .stButton > button::before {
            content: '';
            position: absolute;
            top: 0;
            left: -100%;
            width: 100%;
            height: 100%;
            background: rgba(255, 255, 255, 0.2);
            transition: left 0.3s ease;
        }

        .stButton > button:hover::before {
            left: 100%;
        }

        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: var(--shadow-lg);
        }

        .stButton > button[kind="secondary"] {
            background: white;
            color: var(--primary);
            border: 2px solid var(--primary);
        }

        .stButton > button[kind="secondary"]:hover {
            background: var(--primary);
            color: white;
        }

        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stSelectbox > div > div > select {
            border: 2px solid var(--gray-light);
            border-radius: var(--radius);
            padding: 0.75rem 1rem;
            font-size: 0.875rem;
            transition: var(--transition);
            background: white;
        }

        .stTextInput > div > div > input:focus,
        .stTextArea > div > div > textarea:focus,
        .stSelectbox > div > div > select:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.1);
        }

        .stFileUploader > div > div {
            border: 2px dashed var(--primary-light);
            border-radius: var(--radius-lg);
            padding: 3rem;
            text-align: center;
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.05) 0%, rgba(139, 92, 246, 0.05) 100%);
            transition: var(--transition);
            position: relative;
            overflow: hidden;
        }

        .stFileUploader > div > div::before {
            content: '📁';
            font-size: 3rem;
            position: absolute;
            top: 1rem;
            left: 50%;
            transform: translateX(-50%);
            opacity: 0.2;
        }

        .stFileUploader > div > div:hover {
            border-color: var(--primary);
            background: linear-gradient(135deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%);
        }

        .stProgress > div > div {
            background: var(--gradient-primary);
            border-radius: var(--radius);
            height: 8px;
        }

        .stProgress {
            background: var(--gray-light);
            border-radius: var(--radius);
            overflow: hidden;
        }

        .stTabs {
            background: white;
            border-radius: var(--radius-lg);
            padding: 1rem;
            box-shadow: var(--shadow);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: var(--gray-light);
            padding: 0.5rem;
            border-radius: var(--radius);
        }

        .stTabs [data-baseweb="tab"] {
            background: transparent;
            border: none;
            border-radius: var(--radius);
            padding: 0.75rem 1.5rem;
            font-weight: 600;
            font-size: 0.875rem;
            color: var(--gray-dark);
            transition: var(--transition);
        }

        .stTabs [data-baseweb="tab"]:hover {
            background: rgba(99, 102, 241, 0.1);
            color: var(--primary);
        }

        .stTabs [aria-selected="true"] {
            background: var(--gradient-primary) !important;
            color: white !important;
            box-shadow: var(--shadow);
        }

        .status-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.5rem 1rem;
            border-radius: 9999px;
            font-size: 0.875rem;
            font-weight: 600;
            margin: 0.25rem 0;
        }

        .status-success {
            background: var(--gradient-success);
            color: white;
        }

        .status-error {
            background: var(--gradient-danger);
            color: white;
        }

        .status-warning {
            background: var(--gradient-secondary);
            color: white;
        }

        .status-info {
            background: var(--gradient-primary);
            color: white;
        }

        .quick-actions {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin: 2rem 0;
        }

        .quick-action {
            background: white;
            border: 2px solid var(--gray-light);
            border-radius: var(--radius-lg);
            padding: 1.5rem;
            text-align: center;
            transition: var(--transition);
            cursor: pointer;
            position: relative;
            overflow: hidden;
        }

        .quick-action::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: var(--gradient-primary);
            opacity: 0;
            transition: opacity 0.3s ease;
            transform: rotate(45deg);
        }

        .quick-action:hover::before {
            opacity: 0.1;
        }

        .quick-action:hover {
            border-color: var(--primary);
            transform: translateY(-4px);
            box-shadow: var(--shadow-lg);
        }

        .quick-action-title {
            font-weight: 700;
            color: var(--dark);
            margin: 0;
        }

        .quick-action-desc {
            font-size: 0.875rem;
            color: var(--gray);
            margin: 0.25rem 0 0 0;
        }

        @keyframes pulse {
            0%, 100% { transform: scale(1); opacity: 0.5; }
            50% { transform: scale(1.5); opacity: 0.3; }
        }

        @keyframes slideIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .animate-in {
            animation: slideIn 0.5s ease-out forwards;
        }

        .stButton > button { text-transform: none !important; }

        @media (max-width: 768px) {
            .main .block-container {
                padding: 1rem;
            }
            .hero-header {
                padding: 2rem;
            }
            .hero-header h1 {
                font-size: 2rem;
            }
            .hero-stats {
                flex-direction: column;
                gap: 1rem;
            }
            .quick-actions {
                grid-template-columns: 1fr;
            }
        }

        .stCodeBlock {
            border-radius: var(--radius-lg);
            border: 1px solid var(--gray-light);
            overflow: hidden;
        }

        .css-1d391kg {
            background: white;
            box-shadow: var(--shadow-lg);
        }

        .sidebar-content {
            background: white;
        }

        .streamlit-expanderHeader {
            background: var(--gray-light);
            border-radius: var(--radius);
            padding: 0.75rem 1rem;
            font-weight: 600;
            color: var(--dark);
            transition: var(--transition);
        }

        .streamlit-expanderHeader:hover {
            background: var(--primary-light);
            color: white;
        }
    </style>
    """, unsafe_allow_html=True)


# Initialize session state
def initialize_session_state():
    """Initialize session state with default values."""
    defaults = {
        'history': [],
        'source_code': '',
        'latest_test_cases': [],
        'latest_selected_functions': [],
        'latest_source': 'input_code',
        'class_name': 'original',
        'source_file_name': None,
        'syntax_highlighting': True,
        'llm_choice': 'Ollama',
        'junit_version': 'JUnit 5',
        'uploaded_files_data': [],
        'show_quick_start': True,
    }
    if 'app_state' not in st.session_state:
        st.session_state['app_state'] = defaults
    
    # Load history and determine if user is new
    
    if 'username' in st.session_state and st.session_state.get('authenticated'):
        st.session_state['app_state']['history'] = load_history()
        # Check if history is empty for the user to determine if they are new
        if st.session_state.get('role') == 'admin':
            # For admin, check if there are any non-legacy entries
            non_legacy_history = [h for user, h in st.session_state['app_state']['history'].items() if user != 'legacy']
            st.session_state['app_state']['show_quick_start'] = not any(non_legacy_history)
        else:
            st.session_state['app_state']['show_quick_start'] = len(st.session_state['app_state']['history']) == 0
    else:
        st.session_state['app_state']['show_quick_start'] = True


def load_history_from_file(username: str) -> List[Dict]:
    """Load user-specific history from file."""
    history_file = f"history_{username}.json"
    try:
        if os.path.exists(history_file):
            with open(history_file, "r", encoding="utf-8") as f:
                history = json.load(f)
            logger.debug(f"Loaded history for {username} from {history_file}")
            return history
        logger.debug(f"No history file found for {username} at {history_file}")
        return []
    except Exception as e:
        logger.error(f"Failed to load history for {username}: {str(e)}")
        return []


def load_legacy_history() -> List[Dict]:
    """Load legacy history from test_case_generator_ollama.json."""
    legacy_file = "test_case_generator_ollama.json"
    try:
        if os.path.exists(legacy_file):
            with open(legacy_file, "r", encoding="utf-8") as f:
                history = json.load(f)
            logger.debug(f"Loaded legacy history from {legacy_file}")
            return history
        logger.debug(f"No legacy history file found at {legacy_file}")
        return []
    except Exception as e:
        logger.error(f"Failed to load legacy history: {str(e)}")
        return []


def load_all_users_history() -> Dict[str, List[Dict]]:
    """Load history for all users (for admin), including legacy history."""
    all_history = {}
    try:
        # Load user-specific histories
        for file_name in os.listdir():
            if file_name.startswith("history_") and file_name.endswith(".json"):
                username = file_name[len("history_"):-len(".json")]
                all_history[username] = load_history_from_file(username)
        # Load legacy history as a special 'legacy' key
        all_history['legacy'] = load_legacy_history()
        logger.debug("Loaded history for all users including legacy history")
        return all_history
    except Exception as e:
        logger.error(f"Failed to load all users' history: {str(e)}")
        return {'legacy': load_legacy_history()}


def load_history():
    """Load history based on user role."""
    if st.session_state.get('role') == 'admin':
        return load_all_users_history()  # Includes legacy history
    else:
        return load_history_from_file(st.session_state['username'])


def save_history_to_file(history: List[Dict]):
    """Save user-specific history to file."""
    if not st.session_state.get('authenticated') or 'username' not in st.session_state:
        return
    username = st.session_state['username']
    history_file = f"history_{username}.json"
    try:
        with open(history_file, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        logger.debug(f"Saved history for {username} to {history_file}")
    except Exception as e:
        logger.error(f"Failed to save history for {username}: {str(e)}")


def validate_java_code(code: str) -> bool:
    """Validate Java code by checking if it is non-empty."""
    if not code.strip():
        logger.error("Invalid Java code: Empty code provided")
        return False
    logger.debug("Java code passed validation (non-empty check)")
    return True


class ChromaDBManager:
    def __init__(self, persist_dir: str, collection_name: str):
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    @st.cache_data
    def get_embedding(_self, text: str) -> Optional[List[float]]:
        try:
            logger.debug(f"Generating embedding for text: {text[:50]}...")
            return _self.embedding_model.encode(text).tolist()
        except Exception as e:
            logger.error(f"Embedding error: {str(e)}")
            return None

    def store_code(self, code: str, language: str, file_name: str) -> None:
        try:
            chunks = [code[i:i + 500] for i in range(0, len(code), 400)]
            for i, chunk in enumerate(chunks):
                embedding = self.get_embedding(chunk)
                if embedding:
                    self.collection.add(
                        documents=[chunk],
                        metadatas=[{"language": language, "file_name": file_name}],
                        ids=[f"{language}_{file_name}_{uuid.uuid4().hex}"],
                        embeddings=[embedding]
                    )
            logger.info(f"Code from {file_name} stored in ChromaDB")
        except Exception as e:
            logger.error(f"ChromaDB storage error for {file_name}: {str(e)}")

    @st.cache_data
    def retrieve_context(_self, codes: List[str]) -> str:
        try:
            combined_context = []
            for code in codes:
                embedding = _self.get_embedding(code)
                if embedding:
                    results = _self.collection.query(query_embeddings=[embedding], n_results=10)
                    context = "\n".join(results.get("documents", [[]])[0])
                    combined_context.append(context)
            combined_context = "\n".join(combined_context)
            logger.debug(f"Retrieved combined context: {combined_context[:100]}...")
            return combined_context
        except Exception as e:
            logger.error(f"ChromaDB query error: {str(e)}")
            return ""


class TestCaseGenerator:
    @staticmethod
    def detect_language(code: str) -> Optional[str]:
        """Detect programming language based on code patterns."""
        if not code.strip():
            logger.warning("Empty code provided")
            return None
        pattern = FUNCTION_PATTERNS.get("java")
        if re.search(pattern, code, re.MULTILINE):
            logger.info("Detected language: java")
            return "java"
        logger.warning("Language not recognized")
        return None

    @staticmethod
    def extract_class_name(code: str) -> Optional[str]:
        """Extract class name from Java code."""
        match = re.search(CLASS_PATTERN, code, re.MULTILINE)
        if match:
            class_name = match.group(2)
            logger.info(f"Detected class name: {class_name}")
            return class_name
        logger.warning("No class definition found, using default class name")
        return "SampleClass"

    @staticmethod
    def extract_functions(code: str, language: str) -> List[str]:
        """Extract method names from Java code, including private methods."""
        if language != "java":
            logger.warning(f"Invalid language: {language}")
            return []
        pattern = FUNCTION_PATTERNS.get(language, "")
        matches = re.finditer(pattern, code, re.MULTILINE)
        functions = set(match.group(3) for match in matches if match.group(3))
        logger.info(f"Extracted methods (including private): {functions}")
        return list(functions)

    @staticmethod
    def extract_function_code(code: str, language: str, func_name: str) -> Optional[str]:
        """Extract code for a specific function."""
        if language != "java":
            logger.warning(f"Invalid language: {language}")
            return None
        pattern = FUNCTION_PATTERNS.get(language, "")
        matches = re.finditer(pattern, code, re.MULTILINE)
        for match in matches:
            if match.group(3) == func_name:
                start_pos = match.start()
                lines = code[start_pos:].splitlines()
                func_code = [lines[0]]
                brace_count = 1
                for line in lines[1:]:
                    func_code.append(line)
                    brace_count += line.count("{") - line.count("}")
                    if brace_count == 0:
                        break
                return "\n".join(func_code)
        logger.warning(f"Function {func_name} not found")
        return None

    @staticmethod
    def parse_llm_output(output: str) -> List[Dict[str, str]]:
        """Parse LLM output to extract test cases, excluding import statements."""
        test_cases = []
        pattern = r"Rank\s*(\d+)\s*:\s*(.*?)\s*```(?:java)?\s*\n([\s\S]*?)\n\s*```"
        matches = re.finditer(pattern, output, re.DOTALL | re.MULTILINE)
        for match in matches:
            code = match.group(3).strip()
            code_lines = code.split('\n')
            filtered_code = [line for line in code_lines if not line.strip().startswith('import ')]
            cleaned_code = '\n'.join(filtered_code).strip()
            if cleaned_code:
                test_cases.append({
                    "priority": f"Rank {match.group(1)}",
                    "description": match.group(2).strip(),
                    "code": cleaned_code
                })
        logger.info(f"Parsed {len(test_cases)} test cases")
        return test_cases

    @staticmethod
    @retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
    def generate_test_cases(file_data: List[Dict], selected_functions: Dict[str, List[str]], context: str) -> Optional[List[Dict[str, str]]]:
        """Generate JUnit test cases for methods across multiple files."""
        language = "java"
        selected_code_snippets = []
        method_class_mapping = {}
        method_visibility = {}

        for file_info in file_data:
            code = file_info["code"]
            class_name = file_info["class_name"]
            file_functions = selected_functions.get(class_name, [])
            for func in file_functions:
                func_code = TestCaseGenerator.extract_function_code(code, language, func)
                if func_code:
                    selected_code_snippets.append(f"// Class: {class_name}\n{func_code}")
                    method_class_mapping[func] = class_name
                    if "private " in func_code.split('\n')[0]:
                        method_visibility[func] = "private"
                    else:
                        method_visibility[func] = "public"

        selected_code = "\n\n".join(selected_code_snippets)
        if not selected_code:
            logger.warning("No valid code extracted")
            return None

        junit_version = st.session_state['app_state']['junit_version']
        if junit_version == "JUnit 4.12":
            prompt = f"""
You are an expert in Java unit testing with JUnit 4.12, skilled in creating comprehensive and clear test cases. Your task is to generate unit test cases for the specified Java methods across multiple classes, including private methods using the Java Reflection API. Follow these strict guidelines to produce 6–10 test cases per method, ensuring clarity, diversity, and coverage of various scenarios:

1. **Output Format**: Provide test cases ONLY in the format below, with no additional text, explanations, or code blocks outside the specified structure:
   ```
   Rank [N]: [Brief, clear description of the test case, specifying the scenario or condition tested]
   ```java
   [Complete JUnit 4.12 test method code without imports]
   ```
2. **Test Case Requirements**:
   - Generate 6–10 test cases per method to cover:
     - **Typical cases**: Normal, expected inputs and behavior.
     - **Edge cases**: Boundary values (e.g., min/max values, empty inputs, null inputs).
     - **Error cases**: Invalid inputs or conditions that should throw exceptions or handle errors gracefully.
     - **Special cases**: Any method-specific scenarios (e.g., case sensitivity, specific business logic).
   - Ensure each test case is independent, focused, and tests a single aspect of the method’s behavior.
   - Use descriptive test method names (e.g., `testMethodName_Scenario_ExpectedOutcome`) for clarity.
   - Use assertion methods from org.junit.Assert (e.g., assertEquals, assertTrue, fail) without including imports. For assertEquals, include a descriptive message as the first argument (e.g., assertEquals("message", expected, actual)).
3. **Method Access**:
   - For **public** or **protected** methods, instantiate the class and call the method directly.
   - For **private** methods, use the Java Reflection API (`java.lang.reflect.Method`) to access and invoke the method. Ensure reflection code is correct and handles exceptions appropriately.
4. **Test Code Rules**:
   - Each test method must be public, annotated with `@Test`, and contain no import statements.
   - Do not include package declarations, class-level code, or setup methods (e.g., `@Before`); provide only the test method body.
   - Use realistic and meaningful test data relevant to the method’s purpose.
   - If the method throws exceptions, include tests for both successful execution and exception scenarios.
5. **Input Context**:
   - Methods to test: {', '.join(f'{func} (in {method_class_mapping[func]}, {method_visibility.get(func, "public")})' for func in method_class_mapping)}
   - Context: {context}
   - Code: 
     ```java
     {selected_code}
     ```
6. **Additional Guidelines**:
   - Do not assume the existence of methods or classes not specified in the provided code or context.
   - Ensure test cases are concise, readable, and avoid redundant assertions.
   - For methods with complex logic, prioritize testing key decision points or branches.
   - If the method’s behavior depends on external factors (e.g., system state, dependencies), mock or simulate them appropriately within the test.
   - Avoid generating test cases that are too similar; aim for variety in scenarios.

Output format:
Rank 1: [Brief description of the test case]
```java
[Complete JUnit 4.12 test method code without imports]
```
Rank 2: [Brief description of the test case]
```java
[Complete JUnit 4.12 test method code without imports]
```
[Continue for all test cases, 6–10 per method]
"""
            system_message = "You are a Java unit testing expert for JUnit 4.12. Follow the instructions precisely, using reflection for private methods."
        else:
            prompt = f"""
You are an expert in Java unit testing with JUnit 5, skilled in creating comprehensive and clear test cases. Your task is to generate unit test cases for the specified Java methods across multiple classes, including private methods using the Java Reflection API. Follow these strict guidelines to produce 6–10 test cases per method, ensuring clarity, diversity, and coverage of various scenarios:

1. **Output Format**: Provide test cases ONLY in the format below, with no additional text, explanations, or code blocks outside the specified structure:
   ```
   Rank [N]: [Brief, clear description of the test case, specifying the scenario or condition tested]
   ```java
   [Complete JUnit 5 test method code without imports]
   ```
2. **Test Case Requirements**:
   - Generate 6–10 test cases per method to cover:
     - **Typical cases**: Normal, expected inputs and behavior.
     - **Edge cases**: Boundary values (e.g., min/max values, empty inputs, null inputs).
     - **Error cases**: Invalid inputs or conditions that should throw exceptions or handle errors gracefully.
     - **Special cases**: Any method-specific scenarios (e.g., case sensitivity, specific business logic).
   - Ensure each test case is independent, focused, and tests a single aspect of the method’s behavior.
   - Use descriptive test method names (e.g., `testMethodName_Scenario_ExpectedOutcome`) for clarity.
   - Use assertion methods from org.junit.jupiter.api.Assertions (e.g., assertEquals, assertTrue, assertThrows) without including imports.
3. **Method Access**:
   - For **public** or **protected** methods, instantiate the class and call the method directly.
   - For **private** methods, use the Java Reflection API (`java.lang.reflect.Method`) to access and invoke the method. Ensure reflection code is correct and handles exceptions appropriately.
4. **Test Code Rules**:
   - Each test method must be public, annotated with `@Test`, and contain no import statements.
   - Do not include package declarations, class-level code, or setup methods (e.g., `@BeforeEach`); provide only the test method body.
   - Use realistic and meaningful test data relevant to the method’s purpose.
   - If the method throws exceptions, include tests for both successful execution and exception scenarios.
5. **Input Context**:
   - Methods to test: {', '.join(f'{func} (in {method_class_mapping[func]}, {method_visibility.get(func, "public")})' for func in method_class_mapping)}
   - Context: {context}
   - Code: 
     ```java
     {selected_code}
     ```
6. **Additional Guidelines**:
   - Do not assume the existence of methods or classes not specified in the provided code or context.
   - Ensure test cases are concise, readable, and avoid redundant assertions.
   - For methods with complex logic, prioritize testing key decision points or branches.
   - If the method’s behavior depends on external factors (e.g., system state, dependencies), mock or simulate them appropriately within the test.
   - Avoid generating test cases that are too similar; aim for variety in scenarios.

Output format:
Rank 1: [Brief description of the test case]
```java
[Complete JUnit 5 test method code without imports]
```
Rank 2: [Brief description of the test case]
```java
[Complete JUnit 5 test method code without imports]
```
[Continue for all test cases, 6–10 per method]
"""
            system_message = "You are a Java unit testing expert for JUnit 5. Follow the instructions precisely, using reflection for private methods."

        try:
            llm_choice = st.session_state['app_state']['llm_choice']
            logger.info(f"Generating test cases using {llm_choice} for {junit_version}")

            if llm_choice == 'OpenAI':
                client = openai.OpenAI(api_key=OPENAI_API_KEY)
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=2000,
                    temperature=0.7
                )
                raw_output = response.choices[0].message.content.strip()
            elif llm_choice == 'Groq':
                client = Groq(api_key=GROQ_API_KEY)
                response = client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=2000,
                    temperature=0.7
                )
                raw_output = response.choices[0].message.content.strip()
            elif llm_choice == 'xAI':
                client = openai.OpenAI(api_key=GROK_API_TOKEN, base_url="https://api.x.ai/v1")
                response = client.chat.completions.create(
                    model="grok-3-mini",
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=2000,
                    temperature=0.7
                )
                raw_output = response.choices[0].message.content.strip()
            else:  # Ollama
                response = ollama.chat(
                    model="llama3",
                    messages=[
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": prompt}
                    ]
                )
                raw_output = response['message']['content'].strip()

            test_cases = TestCaseGenerator.parse_llm_output(raw_output)
            return test_cases
        except Exception as e:
            logger.error(f"{llm_choice} API error: {str(e)}")
            raise


def render_hero_header():
    """Render the hero header with stats including AI model."""
    state = st.session_state['app_state']
    total_tests = sum(len(entry['test_cases']) for user_history in state['history'].values() for entry in user_history) if isinstance(state['history'], dict) else sum(len(entry['test_cases']) for entry in state['history'])
    total_sessions = sum(len(user_history) for user_history in state['history'].values()) if isinstance(state['history'], dict) else len(state['history'])
    llm_icons = {
        'Ollama': '🦙',
        'OpenAI': '🤖',
        'Groq': '⚡',
        'xAI': '🎓'
    }
    ai_model = f"{llm_icons.get(state['llm_choice'], '🤖')} {state['llm_choice']}"

    st.markdown(f"""
    <div class="hero-header animate-in">
        <h1>🧪 Java Test Case Generator</h1>
        <p>Generate comprehensive JUnit test cases with AI-powered analysis</p>
        <div class="hero-stats">
            <div class="hero-stat">
                <p class="hero-stat-value">{total_sessions}</p>
                <p class="hero-stat-label">Total Sessions</p>
            </div>
            <div class="hero-stat">
                <p class="hero-stat-value">{total_tests}</p>
                <p class="hero-stat-label">Tests Generated</p>
            </div>
            <div class="hero-stat">
                <p class="hero-stat-value">{state['junit_version']}</p>
                <p class="hero-stat-label">JUnit Version</p>
            </div>
            <div class="hero-stat">
                <p class="hero-stat-value">{ai_model}</p>
                <p class="hero-stat-label">AI Model</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_quick_start():
    """Render quick start guide"""
    if st.session_state['app_state']['show_quick_start']:
        st.markdown("""
        <div class="card animate-in">
            <div class="card-header">
                <div class="card-icon">🚀</div>
                <div>
                    <h3 class="card-title">Quick Start Guide</h3>
                    <p class="card-subtitle">Get started in 3 simple steps</p>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class="quick-action">
                <div class="quick-action-icon">1️⃣</div>
                <p class="quick-action-title">Upload or Write Code</p>
                <p class="quick-action-desc">Upload Java files or paste your code</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="quick-action">
                <div class="quick-action-icon">2️⃣</div>
                <p class="quick-action-title">Select Methods</p>
                <p class="quick-action-desc">Choose methods to test</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="quick-action">
                <div class="quick-action-icon">3️⃣</div>
                <p class="quick-action-title">Generate Tests</p>
                <p class="quick-action-desc">Get AI-powered test cases</p>
            </div>
            """, unsafe_allow_html=True)

        if st.button("Got it! Hide this guide", key="hide_quick_start"):
            st.session_state['app_state']['show_quick_start'] = False
            st.rerun()


def render_sidebar():
    """Render enhanced sidebar"""
    with st.sidebar:
        st.markdown("""
        <div class="card">
            <h3 style="margin-top: 0;">⚙️ Configuration</h3>
        </div>
        """, unsafe_allow_html=True)

        if st.session_state.get('authenticated'):
            st.markdown(f"👤 **Logged in as {st.session_state['username']} ({st.session_state['role'].capitalize()})**")
            if st.button("🚪 Logout"):
                st.session_state.clear()
                st.rerun()

        llm_icons = {
            'Ollama': '🦙',
            'OpenAI': '🤖',
            'Groq': '⚡',
            'xAI': '🎓'
        }

        llm_choice = st.selectbox(
            "AI Model",
            list(llm_icons.keys()),
            index=list(llm_icons.keys()).index(st.session_state['app_state']['llm_choice']),
            format_func=lambda x: f"{llm_icons[x]} {x}",
            help="Choose the AI model for test generation",
            key="llm_choice_select"
        )

        if st.session_state['app_state']['llm_choice'] != llm_choice:
            st.session_state['app_state']['llm_choice'] = llm_choice

        junit_version = st.selectbox(
            "Testing Framework",
            ["JUnit 5", "JUnit 4.12"],
            index=0 if st.session_state['app_state']['junit_version'] == 'JUnit 5' else 1,
            help="Choose JUnit version for test generation",
            key="junit_version_select"
        )

        if st.session_state['app_state']['junit_version'] != junit_version:
            st.session_state['app_state']['junit_version'] = junit_version

        st.markdown("---")

        st.markdown("### 🚀 Quick Actions")

        col1, col2 = st.columns(2)
        with col1:
            if st.button("🔄 Reset", use_container_width=True, key="reset_button"):
                st.session_state.clear()
                st.session_state['authenticated'] = True
                st.session_state['username'] = st.session_state.get('username', 'unknown')
                st.session_state['role'] = st.session_state.get('role', 'user')
                initialize_session_state()
                st.rerun()

        st.markdown("---")

        with st.expander("⚙️ Advanced Settings"):
            st.session_state['app_state']['syntax_highlighting'] = st.toggle(
                "Syntax Highlighting",
                value=st.session_state['app_state']['syntax_highlighting'],
                key="syntax_toggle"
            )

            st.markdown("### 🔑 API Keys")
            st.info("Set your API keys in the .env file")

        with st.expander("❓ Need Help?"):
            st.markdown("""
            **Tips:**
            - Upload multiple Java files at once
            - Use reflection for private methods
            - Switch models for different perspectives
            - Check logs for detailed errors
            """)


def display_test_cases(test_cases: List[Dict[str, str]], file_data: List[Dict]):
    """Display generated test cases with enhanced UI"""
    junit_version = st.session_state['app_state']['junit_version']
    llm_choice = st.session_state['app_state']['llm_choice']

    st.markdown(f"""
    <div class="card animate-in">
        <div class="card-header">
            <div class="card-icon">✅</div>
            <div>
                <h3 class="card-title">Generated {junit_version} Tests</h3>
                <p class="card-subtitle">Generated using {llm_choice} • {len(test_cases)} test cases</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    tab_names = [f"Test {i + 1}" for i in range(len(test_cases))]
    tabs = st.tabs(tab_names)

    for idx, (tab, test_case) in enumerate(zip(tabs, test_cases)):
        with tab:
            st.markdown(f"""
            <div class="status-badge status-info">
                {test_case['priority']}
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"**{test_case['description']}**")
            st.code(test_case['code'], language="java" if st.session_state['app_state']['syntax_highlighting'] else None)

    if test_cases:
        test_class_name = "CombinedTest"
        import_statements = "import java.lang.reflect.Method;\n"
        if junit_version == "JUnit 4.12":
            import_statements += "import org.junit.Test;\nimport static org.junit.Assert.*;\n"
        else:
            import_statements += "import org.junit.jupiter.api.Test;\nimport static org.junit.jupiter.api.Assertions.*;\n"

        test_class_code = f"""{import_statements}
public class {test_class_name} {{
    {"\n\n    ".join(test_case['code'] for test_case in test_cases)}
}}
"""
        col1, col2 = st.columns([3, 1])
        with col2:
            st.download_button(
                label="📥 Download Tests",
                data=test_class_code,
                file_name=f"{test_class_name}.java",
                mime="text/plain",
                key="download_test_cases",
                use_container_width=True
            )


def save_to_history(file_data: List[Dict], selected_functions: Dict[str, List[str]], test_cases: List[Dict[str, str]],
                    source: str, all_methods: bool = False):
    """Save test case generation to user-specific history"""
    method_class_mapping = {}
    for file_info in file_data:
        class_name = file_info["class_name"]
        for func in selected_functions.get(class_name, []):
            method_class_mapping[func] = class_name

    entry = {
        'file_data': file_data,
        'language': "java",
        'selected_functions': selected_functions,
        'method_class_mapping': method_class_mapping,
        'test_cases': test_cases,
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'source': source,
        'llm_used': st.session_state['app_state']['llm_choice'],
        'junit_version': st.session_state['app_state']['junit_version'],
        'all_methods': all_methods
    }
    
    if isinstance(st.session_state['app_state']['history'], dict):
        if st.session_state['username'] not in st.session_state['app_state']['history']:
            st.session_state['app_state']['history'][st.session_state['username']] = []
        st.session_state['app_state']['history'][st.session_state['username']].append(entry)
    else:
        st.session_state['app_state']['history'].append(entry)
    
    save_history_to_file(st.session_state['app_state']['history'][st.session_state['username']] if isinstance(st.session_state['app_state']['history'], dict) else st.session_state['app_state']['history'])


def render_file_upload_section():
    """Render file upload section with enhanced UI"""
    st.markdown("""
    <div class="card">
        <div class="card-header">
            <div class="card-icon">📁</div>
            <div>
                <h3 class="card-title">Upload Java Files</h3>
                <p class="card-subtitle">Upload one or more Java files to analyze</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Drop your Java files here",
        type=["java"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key="file_uploader"
    )

    if uploaded_files:
        st.markdown(f"""
        <div class="status-badge status-success">
            ✅ {len(uploaded_files)} file(s) uploaded
        </div>
        """, unsafe_allow_html=True)

        for file in uploaded_files:
            st.markdown(f"📄 **{file.name}** ({file.size} bytes)")

    return uploaded_files


def render_code_input_section():
    """Render code input section with enhanced UI"""
    st.markdown("""
    <div class="card">
        <div class="card-header">
            <div class="card-icon">✏️</div>
            <div>
                <h3 class="card-title">Write Java Code</h3>
                <p class="card-subtitle">Paste your Java code directly</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    code_input = st.text_area(
        "Java Code",
        height=400,
        placeholder="""public class Calculator {
    public int add(int a, int b) {
        return a + b;
    }
    
    private int subtract(int a, int b) {
        return a - b;
    }
}""",
        label_visibility="collapsed",
        key="code_input"
    )

    if st.button("🔍 Analyze Code", type="primary", use_container_width=True, key="analyze_code"):
        if code_input.strip():
            return code_input
        else:
            st.error("Please enter some Java code first")

    return ""


def render_method_selection(functions_by_class):
    """Render method selection with enhanced UI"""
    st.markdown("""
    <div class="card">
        <div class="card-header">
            <div class="card-icon">🎯</div>
            <div>
                <h3 class="card-title">Select Methods to Test</h3>
                <p class="card-subtitle">Choose specific methods or test all</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    generate_all = st.checkbox("🔄 Generate tests for all methods", value=False, key="generate_all")

    selected_functions = {}

    if not generate_all:
        for class_name, functions in functions_by_class.items():
            if functions:
                with st.expander(f"📋 Class: {class_name}", expanded=True):
                    selected = st.multiselect(
                        "Select methods:",
                        functions,
                        key=f"methods_{class_name}",
                        label_visibility="collapsed"
                    )
                    if selected:
                        selected_functions[class_name] = selected
    else:
        selected_functions = functions_by_class.copy()

    return selected_functions, generate_all


def process_files_and_generate_tests(files, chroma_manager, test_generator):
    """Process uploaded files and generate tests"""
    file_data = []

    for file in files:
        code = file.read().decode("utf-8")
        if not validate_java_code(code):
            continue

        language = test_generator.detect_language(code)
        if not language:
            continue

        class_name = test_generator.extract_class_name(code)
        functions = test_generator.extract_functions(code, language)

        file_data.append({
            "file_name": file.name,
            "code": code,
            "class_name": class_name,
            "functions": functions
        })

    if not file_data:
        st.error("No valid Java files found")
        return

    st.markdown("### 📋 Extracted Information")
    for data in file_data:
        with st.expander(f"📄 {data['file_name']}"):
            st.markdown(f"**Class:** `{data['class_name']}`")
            st.markdown(f"**Methods:** {', '.join(data['functions'])}")

    functions_by_class = {data['class_name']: data['functions'] for data in file_data}
    selected_functions, generate_all = render_method_selection(functions_by_class)

    if st.button("🚀 Generate Tests", type="primary", use_container_width=True, key="generate_tests"):
        if not selected_functions:
            st.warning("Please select at least one method")
        else:
            with st.spinner("Generating test cases..."):
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)

                for data in file_data:
                    chroma_manager.store_code(data['code'], 'java', data['file_name'])

                context = chroma_manager.retrieve_context([data['code'] for data in file_data])
                test_cases = test_generator.generate_test_cases(file_data, selected_functions, context)

                if test_cases:
                    display_test_cases(test_cases, file_data)
                    save_to_history(file_data, selected_functions, test_cases, "uploaded_files", all_methods=generate_all)
                    st.success("✅ Test cases generated successfully!")
                else:
                    st.error("Failed to generate test cases")


def display_history():
    """Display history with admin seeing all users' history and legacy history, with download option"""
    history = st.session_state['app_state']['history']
    is_admin = st.session_state.get('role') == 'admin'

    if not history:
        st.info("No history available yet. Generate some test cases to build your history!")
        return

    st.markdown("""
    <div class="card">
        <div class="card-header">
            <div class="card-icon">📜</div>
            <div>
                <h3 class="card-title">Generation History</h3>
                <p class="card-subtitle">Browse and download your previous test generations</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        model_filter = st.selectbox(
            "Filter by AI Model",
            ["All"] + sorted(list(set(
                entry.get('llm_used', 'Unknown')
                for user_history in (history.values() if is_admin else [history])
                for entry in user_history
            ))),
            label_visibility="collapsed",
            key="model_filter"
        )

    with col2:
        if st.button("🗑️ Clear History", type="secondary", key="clear_history"):
            if is_admin:
                for username in history:
                    if username != 'legacy':  # Don't clear legacy history
                        history[username] = []
                        save_history_to_file([])
            else:
                st.session_state['app_state']['history'] = []
                save_history_to_file([])
            st.rerun()

    if is_admin:
        user_filter = st.selectbox(
            "Filter by User",
            ["All"] + sorted([k for k in history.keys() if k != 'legacy']) + ["Legacy"],
            label_visibility="collapsed",
            key="user_filter"
        )
        for username, user_history in sorted(history.items()):
            if user_filter != "All" and username != user_filter:
                continue
            if not user_history:
                continue
            display_name = "Legacy History" if username == 'legacy' else f"User: {username}"
            st.markdown(f"### 👤 {display_name}")
            filtered_history = [entry for entry in user_history if model_filter == "All" or entry.get('llm_used') == model_filter]
            for idx, entry in enumerate(reversed(filtered_history)):
                with st.expander(f"📅 {entry['timestamp']} - {entry.get('llm_used', 'Unknown')}", expanded=False):
                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.markdown(f"**Model:** {entry.get('llm_used', 'Unknown')}")
                        st.markdown(f"**JUnit Version:** {entry.get('junit_version', 'Unknown')}")
                        st.markdown(f"**Source:** {entry['source']}")
                    with col2:
                        if username != 'legacy':  # Prevent deletion of legacy history
                            if st.button("Delete", key=f"del_{username}_{idx}", type="secondary"):
                                history[username].remove(entry)
                                if username != 'legacy':
                                    save_history_to_file(history[username])
                                st.rerun()
                        # Generate test class code for download
                        test_class_name = "CombinedTest"
                        import_statements = "import java.lang.reflect.Method;\n"
                        if entry.get('junit_version') == "JUnit 4.12":
                            import_statements += "import org.junit.Test;\nimport static org.junit.Assert.*;\n"
                        else:
                            import_statements += "import org.junit.jupiter.api.Test;\nimport static org.junit.jupiter.api.Assertions.*;\n"
                        test_class_code = f"""{import_statements}
public class {test_class_name} {{
    {"\n\n    ".join(test_case['code'] for test_case in entry['test_cases'])}
}}
"""
                        st.download_button(
                            label="📥 Download Tests",
                            data=test_class_code,
                            file_name=f"{test_class_name}_{entry['timestamp'].replace(' ', '_').replace(':', '-')}.java",
                            mime="text/plain",
                            key=f"download_{username}_{idx}",
                            type="secondary"
                        )
                    st.markdown("**Generated Tests:**")
                    for test in entry['test_cases']:
                        st.code(test['code'], language="java")
    else:
        filtered_history = [entry for entry in history if model_filter == "All" or entry.get('llm_used') == model_filter]
        for idx, entry in enumerate(reversed(filtered_history)):
            with st.expander(f"📅 {entry['timestamp']} - {entry.get('llm_used', 'Unknown')}", expanded=False):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"**Model:** {entry.get('llm_used', 'Unknown')}")
                    st.markdown(f"**JUnit Version:** {entry.get('junit_version', 'Unknown')}")
                    st.markdown(f"**Source:** {entry['source']}")
                with col2:
                    if st.button("Delete", key=f"del_{idx}", type="secondary"):
                        st.session_state['app_state']['history'].remove(entry)
                        save_history_to_file(st.session_state['app_state']['history'])
                        st.rerun()
                    # Generate test class code for download
                    test_class_name = "CombinedTest"
                    import_statements = "import java.lang.reflect.Method;\n"
                    if entry.get('junit_version') == "JUnit 4.12":
                        import_statements += "import org.junit.Test;\nimport static org.junit.Assert.*;\n"
                    else:
                        import_statements += "import org.junit.jupiter.api.Test;\nimport static org.junit.jupiter.api.Assertions.*;\n"
                    test_class_code = f"""{import_statements}
public class {test_class_name} {{
    {"\n\n    ".join(test_case['code'] for test_case in entry['test_cases'])}
}}
"""
                    st.download_button(
                        label="📥 Download Tests",
                        data=test_class_code,
                        file_name=f"{test_class_name}_{entry['timestamp'].replace(' ', '_').replace(':', '-')}.java",
                        mime="text/plain",
                        key=f"download_{idx}",
                        type="secondary"
                    )
                st.markdown("**Generated Tests:**")
                for test in entry['test_cases']:
                    st.code(test['code'], language="java")


def main():
    """Main application function"""
    initialize_users_file()

    if not st.session_state.get('authenticated', False):
        login_page()
        return

    initialize_session_state()
    load_custom_css()

    if 'app_state' not in st.session_state or 'show_quick_start' not in st.session_state['app_state']:
        st.error("Session state initialization failed. Please refresh the page.")
        return

    render_hero_header()
    render_sidebar()

    if st.session_state['app_state']['show_quick_start']:
        render_quick_start()

    try:
        chroma_manager = ChromaDBManager(CHROMA_PERSIST_DIR, CHROMA_COLLECTION_NAME)
        test_generator = TestCaseGenerator()
    except Exception as e:
        st.error(f"Failed to initialize application: {str(e)}")
        logger.error(f"Initialization error: {str(e)}")
        return

    tab1, tab2, tab3 = st.tabs(["📁 Upload Files", "✏️ Write Code", "📜 History"])

    with tab1:
        uploaded_files = render_file_upload_section()
        if uploaded_files:
            process_files_and_generate_tests(uploaded_files, chroma_manager, test_generator)

    with tab2:
        code_input = render_code_input_section()
        if code_input:
            if validate_java_code(code_input):
                language = test_generator.detect_language(code_input)
                if language:
                    class_name = test_generator.extract_class_name(code_input)
                    functions = test_generator.extract_functions(code_input, language)

                    if functions:
                        file_data = [{
                            "file_name": "input_code.java",
                            "code": code_input,
                            "class_name": class_name,
                            "functions": functions
                        }]

                        st.markdown("### 📋 Extracted Information")
                        st.markdown(f"**Class:** `{class_name}`")
                        st.markdown(f"**Methods:** {', '.join(functions)}")

                        functions_by_class = {class_name: functions}
                        selected_functions, generate_all = render_method_selection(functions_by_class)

                        if st.button("🚀 Generate Tests", type="primary", use_container_width=True, key="gen_code"):
                            if not selected_functions:
                                st.warning("Please select at least one method")
                            else:
                                with st.spinner("Generating test cases..."):
                                    progress_bar = st.progress(0)
                                    for i in range(100):
                                        time.sleep(0.01)
                                        progress_bar.progress(i + 1)

                                    chroma_manager.store_code(code_input, language, "input_code.java")
                                    context = chroma_manager.retrieve_context([code_input])
                                    test_cases = test_generator.generate_test_cases(file_data, selected_functions, context)

                                    if test_cases:
                                        display_test_cases(test_cases, file_data)
                                        save_to_history(file_data, selected_functions, test_cases, "input_code",
                                                        all_methods=generate_all)
                                        st.success("✅ Test cases generated successfully!")
                                    else:
                                        st.error("Failed to generate test cases")

    with tab3:
        display_history()


if __name__ == "__main__":
    main()