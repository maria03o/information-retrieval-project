import os

# Project paths

# BASE DIRECTORY OF LTR
BASE_LTR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# BASE DIRECTORY OF PROJECT RI
BASE_RI = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(BASE_RI, 'data')
RESULTS_DIR = os.path.join(BASE_LTR, 'results')

# Data files
DOC_TERM_FILE = os.path.join(DATA_DIR, 'doc_term.csv')
INVERTED_INDEX_FILE = os.path.join(DATA_DIR, 'inverted_index.csv')
QUERIES_FILE = os.path.join(DATA_DIR, 'queries.csv')
RELEVANCE_FILE = os.path.join(DATA_DIR, 'relevance.csv')

# General parameters
RANDOM_STATE = 42
TEST_SIZE = 0.3

# Feature extraction
BM25_K1 = 1.2
BM25_B = 0.75

# Feature names
FEATURE_NAMES = [
    'TF-IDF Sum',
    'TF-IDF Max',
    'TF-IDF Avg',
    'Query Coverage',
    'BM25',
    'Cosine Sim',
    'Query Len',
    'Doc Len',
    'Match Count',
    'IDF Coverage',
    'TF-IDF Var',
    'TF-IDF Min'
]
# Create directories
for directory in [DATA_DIR, RESULTS_DIR]:
    os.makedirs(directory, exist_ok=True)