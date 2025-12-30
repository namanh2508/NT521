# ============================================================================
# EXPLOITGEN - LOCAL VERSION
# Template-Augmented Exploit Code Generation based on CodeBERT
# ============================================================================

# ============================================================================
# CELL 1A: Initial Setup for LOCAL
# ============================================================================
import subprocess
import os

def setup():
    print("=" * 80)
    print("EXPLOITGEN - CELL 1A: Package Installation (LOCAL)")
    print("=" * 80)

    # Cài đặt các packages cần thiết
    print("\nInstalling additional packages...")
    subprocess.run(["pip", "install", "rouge-score", "nltk", "astor", "-q"])
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm", "-q"])

    print("\n" + "="*80)
    print("✅ Packages installed!")
    print("="*80)
    print("Nếu có lỗi import, hãy restart Python và chạy lại.")
    print("="*80)

# Gọi hàm
if __name__ == "__main__":
    setup()

# ============================================================================
# CELL 1B: Environment Setup (LOCAL)
# ============================================================================
import os
import warnings
import numpy as np
import torch
import transformers
import spacy

def init_environment():
    print("=" * 80)
    print("EXPLOITGEN - CELL 1B: Environment Configuration (LOCAL)")
    print("=" * 80)

    # Setup environment
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    warnings.filterwarnings('ignore')

    # Verify versions
    print(f"✓ NumPy version: {np.__version__}")
    print(f"✓ PyTorch version: {torch.__version__}")

    # Test imports
    try:
        print("✓ All packages loaded successfully!")

        # Check Device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"\n✓ Using device: {device}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
            mem = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"  VRAM: {mem:.2f} GB")
        else:
            print("  ⚠ WARNING: You are running on CPU. Training will be very slow!")

    except Exception as e:
        print(f"❌ Import error: {e}")
        print("Please run Cell 1A again or Restart Runtime.")

    print("✓ Environment setup complete!")

# ⭐ QUAN TRỌNG: Gọi hàm để chạy code
if __name__ == "__main__":
    init_environment()

# ============================================================================
# CELL 2: CONFIGURATION (ĐÃ TỐI ƯU THEO PHÂN TÍCH)
# ============================================================================

import torch
import random
import numpy as np
import os

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# === PATHS CONFIGURATION FOR LOCAL ===
# ⭐ QUAN TRỌNG: Thay đổi đường dẫn theo cấu trúc thư mục local của bạn
# Cấu trúc thư mục đề xuất:
# ./data/       <- Chứa datasets
# ./output/     <- Chứa model outputs

# Lấy đường dẫn thư mục chứa script này
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else os.getcwd()
LOCAL_INPUT = os.path.join(BASE_DIR, 'data')     # Dataset input
LOCAL_OUTPUT = os.path.join(BASE_DIR, 'output')  # Output (models)

DATASET_PATH = LOCAL_INPUT
OUTPUT_PATH = LOCAL_OUTPUT

# Tạo thư mục nếu chưa tồn tại
os.makedirs(LOCAL_INPUT, exist_ok=True)
os.makedirs(LOCAL_OUTPUT, exist_ok=True)

# Input paths - SPoC dataset (3 files)
# Cấu trúc local: data/spoc/spoc-train-train.tsv
SPOC_TRAIN = os.path.join(DATASET_PATH, 'spoc', 'spoc-train-train.tsv')
SPOC_EVAL = os.path.join(DATASET_PATH, 'spoc', 'spoc-train-eval.tsv')
SPOC_TEST = os.path.join(DATASET_PATH, 'spoc', 'spoc-train-test.tsv')

# Exploit datasets
# Cấu trúc local: data/assembly/train.csv
ASSEMBLY_TRAIN = os.path.join(DATASET_PATH, 'assembly', 'train.csv')
ASSEMBLY_DEV = os.path.join(DATASET_PATH, 'assembly', 'dev.csv')
ASSEMBLY_TEST = os.path.join(DATASET_PATH, 'assembly', 'test.csv')
PYTHON_TRAIN = os.path.join(DATASET_PATH, 'python', 'train.csv')
PYTHON_DEV = os.path.join(DATASET_PATH, 'python', 'dev.csv')
PYTHON_TEST = os.path.join(DATASET_PATH, 'python', 'test.csv')

# SQL dataset - FUTURE WORK theo bài báo
SQL_TRAIN = os.path.join(DATASET_PATH, 'SQL', 'train.csv')
SQL_DEV = os.path.join(DATASET_PATH, 'SQL', 'dev.csv')
SQL_TEST = os.path.join(DATASET_PATH, 'SQL', 'test.csv')

# Shell/Bash dataset - NL2Bash data
SHELL_TRAIN = os.path.join(DATASET_PATH, 'Shell', 'train.csv')
SHELL_DEV = os.path.join(DATASET_PATH, 'Shell', 'dev.csv')
SHELL_TEST = os.path.join(DATASET_PATH, 'Shell', 'test.csv')

# Output paths (local - có thể ghi)
OUTPUT_DAPT = os.path.join(OUTPUT_PATH, 'dapt-model')
OUTPUT_TAPT = os.path.join(OUTPUT_PATH, 'fg-codebert')
OUTPUT_STAGE1_RAW = os.path.join(OUTPUT_PATH, 'stage1-raw-encoder')
OUTPUT_STAGE1_TEMP = os.path.join(OUTPUT_PATH, 'stage1-temp-encoder')
OUTPUT_FINAL = os.path.join(OUTPUT_PATH, 'exploitgen-final')

# Create output directories
for path in [OUTPUT_DAPT, OUTPUT_TAPT, OUTPUT_STAGE1_RAW,
             OUTPUT_STAGE1_TEMP, OUTPUT_FINAL]:
    os.makedirs(path, exist_ok=True)

# Kiểm tra dataset tồn tại
print(f"\n📂 Checking local paths...")
print(f"  Base Dir:   {BASE_DIR}")
print(f"  Input:      {LOCAL_INPUT}")
print(f"  Output:     {LOCAL_OUTPUT}")
if os.path.exists(LOCAL_INPUT):
    contents = os.listdir(LOCAL_INPUT)
    if contents:
        print(f"  ✓ Input dataset found!")
        print(f"    Contents: {contents[:5]}...")
    else:
        print(f"  ⚠ Input folder exists but is EMPTY!")
        print(f"  → Đặt datasets vào: {LOCAL_INPUT}")
else:
    print(f"  ⚠ Input dataset NOT found!")
    print(f"  → Tạo thư mục: {BASE_DIR}")
    print(f"  → Đặt datasets vào: {LOCAL_INPUT}")
    print(f"  → Cấu trúc: data/assembly/, data/python/, data/Shell/, data/SQL/")

# === ⭐ HYPERPARAMETERS - THEO PAPER ExploitGen ===
CONFIG = {
    # DAPT - THEO PAPER
    'dapt_epochs': 1,
    'dapt_batch_size': 32,
    'dapt_lr': 4e-5,
    'dapt_max_steps': 30000,      # Paper: 30K steps

    # TAPT - THEO PAPER
    'tapt_epochs': 5,
    'tapt_batch_size': 32,
    'tapt_lr': 4e-5,              # Paper: 4e-5

    # Stage 1 - THEO PAPER: 50 epochs max, early stop on ROUGE-W
    'stage1_epochs': 50,          # Paper: max 50 epochs
    'stage1_batch_size': 32,      # Paper: 32
    'stage1_lr': 4e-5,            # Paper: 4e-5
    'stage1_patience': 3,         # Early stopping

    # Stage 2 - THEO PAPER: 50 epochs max
    'stage2_epochs': 50,          # Paper: max 50 epochs
    'stage2_batch_size': 32,      # Paper: 32
    'stage2_lr': 4e-5,            # Paper: 4e-5
    'gradient_accumulation_steps': 1,  # Paper: không dùng accumulation
    'stage2_patience': 3,         # Early stopping based on ROUGE-W

    # Model - THEO PAPER
    'max_length': 64,             # Paper: max_source_length = max_target_length = 64
    'decoder_layers': 6,          # Paper: 6 layers
    'beam_size': 10,              # Paper: beam size = 10

    # System
    'num_workers': 0,
}

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\n✓ Using device: {device}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# ============================================================================
# CELL 3: ADVANCED TEMPLATE PARSER - THEO OURCANONICAL.PY GỐC
# ============================================================================

import re
import ast
import spacy
from collections import OrderedDict
from typing import Tuple, Dict, List
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# REGEX PATTERNS (Từ OurCanonical.py gốc)
# ============================================================================
QUOTED_STRING_RE = re.compile(r"(?P<quote>[`'\"])(?P<string>.*?)(?P=quote)")
BRACKET_STRING_RE = re.compile(r"\[(.*?)\]")
CAMEL_CASE = re.compile(r"(?<=\W)[a-z]*[A-Z]\w+")
UNDERSCORED_TOKENS = re.compile(r"(?<=\W)[a-z]+_\w+")
HEX_TOKENS = re.compile(r"(?<=\W)0x[a-f0-9]+")
HEX_ARRAY = re.compile(r"(?<=\W)[, ]*0x[a-f0-9]+,*")
FUNC_NAME = re.compile(r"[\w]+(?= function)|[\w]+(?= routine)")
MATH_EXP = re.compile(r"((\d+\.?\d+|\w+)( ?)(?:[\+\-\*\/\%])( ?))+(\d+\.?\d+|\w+)")
BYTE_ARRAY = re.compile(r"b? ?\"? ?\\x[0-9a-z\\]+ ?\"?")

# Reserved words
PYTHON_RESERVED = ['and', 'except', 'lambda', 'with', 'as', 'finally', 'nonlocal', 'while',
                   'assert', 'yield', 'break', 'for', 'not', 'class', 'from', 'or', 'continue',
                   'global', 'pass', 'def', 'if', 'raise', 'del', 'import', 'return', 'elif',
                   'in', 'else', 'is', 'try']

ASSEMBLY_RESERVED = ['label', 'address', 'location', 'value', 'flag', 'variable', 'memory',
                     'bytes', 'byte', 'register', 'result', 'bits', 'operation', 'comparison',
                     'pointer', 'data', 'between', 'equal', 'if', 'else', 'by', 'stack',
                     'are', 'not', 'operand', 'with', 'representation', 'sh', 'execve',
                     'syscall', 'system', 'call', 'bin', 'word', 'dword', 'double', 'section',
                     'doubleword', '/bin', '/sh', 'routine', 'registers', 'shellcode',
                     'encoded', 'function', '//sh', 'contents', 'content', 'than', 'lower',
                     'lowest', 'greater', 'higher', 'less']

ASSEMBLY_REGISTERS = {'eax', 'ebx', 'ecx', 'edx', 'esi', 'edi', 'ebp', 'esp',
                      'ax', 'bx', 'cx', 'dx', 'si', 'di', 'bp', 'sp',
                      'al', 'bl', 'cl', 'dl', 'ah', 'bh', 'ch', 'dh',
                      'cs', 'ds', 'es', 'fs', 'gs', 'ss', 'rax', 'rbx',
                      'rcx', 'rdx', 'rsi', 'rdi', 'rbp', 'rsp'}

# Shell/Bash reserved words (from NL2Bash)
SHELL_RESERVED = ['if', 'then', 'else', 'elif', 'fi', 'case', 'esac', 'for', 'select',
                  'while', 'until', 'do', 'done', 'in', 'function', 'time', 'coproc',
                  'echo', 'printf', 'read', 'cd', 'pwd', 'pushd', 'popd', 'dirs',
                  'let', 'eval', 'set', 'unset', 'export', 'declare', 'typeset',
                  'readonly', 'local', 'source', 'alias', 'unalias', 'bind', 'builtin',
                  'caller', 'command', 'enable', 'help', 'logout', 'mapfile', 'readarray',
                  'test', 'true', 'false', 'exec', 'exit', 'return', 'break', 'continue',
                  'shift', 'times', 'trap', 'wait', 'suspend', 'disown', 'bg', 'fg', 'jobs',
                  'kill', 'getopts', 'hash', 'type', 'ulimit', 'umask', 'shopt',
                  'find', 'grep', 'sed', 'awk', 'xargs', 'sort', 'cut', 'tr', 'wc',
                  'cat', 'head', 'tail', 'ls', 'cp', 'mv', 'rm', 'mkdir', 'rmdir',
                  'chmod', 'chown', 'ln', 'touch', 'file', 'stat', 'du', 'df',
                  'tar', 'gzip', 'gunzip', 'zip', 'unzip', 'ssh', 'scp', 'curl', 'wget',
                  'pipe', 'redirect', 'stdin', 'stdout', 'stderr', 'input', 'output',
                  'directory', 'directories', 'file', 'files', 'folder', 'path', 'name',
                  'extension', 'size', 'content', 'contents', 'line', 'lines', 'word',
                  'character', 'pattern', 'match', 'matches', 'result', 'results',
                  'command', 'commands', 'option', 'options', 'argument', 'arguments',
                  'flag', 'flags', 'parameter', 'parameters', 'variable', 'variables',
                  'current', 'recursive', 'recursively', 'all', 'each', 'every', 'any',
                  'first', 'last', 'number', 'count', 'list', 'print', 'display', 'show',
                  'the', 'a', 'an', 'in', 'of', 'to', 'from', 'with', 'by', 'for', 'and', 'or']

# SQL reserved words
SQL_RESERVED = ['select', 'from', 'where', 'and', 'or', 'not', 'in', 'like', 'between',
                'is', 'null', 'as', 'on', 'join', 'left', 'right', 'inner', 'outer',
                'cross', 'full', 'natural', 'using', 'order', 'by', 'asc', 'desc',
                'group', 'having', 'limit', 'offset', 'union', 'intersect', 'except',
                'all', 'distinct', 'top', 'into', 'values', 'insert', 'update', 'delete',
                'set', 'create', 'alter', 'drop', 'truncate', 'table', 'database',
                'index', 'view', 'trigger', 'procedure', 'function', 'if', 'else',
                'case', 'when', 'then', 'end', 'exists', 'any', 'some', 'count', 'sum',
                'avg', 'min', 'max', 'cast', 'convert', 'coalesce', 'nullif',
                'primary', 'key', 'foreign', 'references', 'constraint', 'unique',
                'check', 'default', 'auto_increment', 'identity', 'serial',
                'varchar', 'char', 'text', 'int', 'integer', 'bigint', 'smallint',
                'decimal', 'numeric', 'float', 'double', 'real', 'boolean', 'bool',
                'date', 'time', 'datetime', 'timestamp', 'year', 'month', 'day',
                'column', 'columns', 'row', 'rows', 'record', 'records', 'field',
                'value', 'result', 'query', 'subquery', 'alias', 'name', 'type',
                'the', 'a', 'an', 'to', 'from', 'with', 'for', 'of', 'that', 'which']

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return s.isnumeric()

def check_if_tagged(matches, match):
    for m in matches:
        if match in m:
            return True
    return False

def get_var_num(txt, matches, match):
    list_m = []
    for m in matches:
        if m in txt:
            list_m.append((m, txt.index(m)))
    list_m = sorted(list_m, key=lambda k: k[1])
    list_m = [l[0] for l in list_m]
    try:
        return list_m.index(match)
    except:
        return len(list_m)

def replace_strings_in_ast(py_ast, string2slot):
    """Replace strings in Python AST"""
    for node in ast.walk(py_ast):
        for k, v in list(vars(node).items()):
            if k in ('lineno', 'col_offset', 'ctx'):
                continue
            if isinstance(v, str):
                if v in string2slot:
                    setattr(node, k, string2slot[v])

# ============================================================================
# CANONICAL CLASS - IMPLEMENT ĐẦY ĐỦ THEO PAPER
# ============================================================================
class Canonical:
    """
    Full implementation of Template Parser from ExploitGen paper.
    Includes:
    - spaCy NLP for dependency parsing
    - AST parsing for Python code
    - Domain-specific rules for Assembly vs Python
    """

    def __init__(self, language='python'):
        self.language = language.lower()
        self.nlp = None

        # Configure based on language
        if self.language == 'assembly':
            self.remove = []
            self.replace = {
                ' in ': ' ', ' of ': ' ', ' into ': ' ', ' a ': ' ', ' an ': ' ',
                ' to ': ' ', ' at ': ' ', ' on ': ' ', ' onto ': ' ', ' from ': ' ',
                ' each ': ' ', ' with ': ' ', ' as ': ' ', ' between ': ' ',
                ' there ': ' ', ' itself ': ' ', ' the ': ' ', ' by ': ' ',
                ' are ': ' ', ' is ': ' ', ' than ': ' '
            }
            self.escape_words = ['is', 'be', 'the', 'into', 'of', 'to', 'in', 'onto',
                                'at', 'has', 'from', 'it', 'an', 'a', 'and', 'method',
                                'tuple', 'list', 'dictionary', 'function', 'string',
                                '/', 'or', 'xor', 'our', ''] + ASSEMBLY_RESERVED
        elif self.language == 'shell':
            # Shell/Bash specific configuration
            self.remove = ["how (do|can|should|would) (i|you)",
                          '[a-z ]*(possible|way|how) to ',
                          '(is there an? )?(in a )?(simple)|(easy) way( to)?|simply|easily',
                          'cant?( (i)|(you)|(we))?',
                          '(using|with|in) (bash|shell|terminal|command line)']
            self.replace = {
                ' an?[ .]': ' ', ' the ': ' ', ' a ': ' ',
                ' in ': ' ', ' of ': ' ', ' to ': ' ', ' from ': ' ',
                ' with ': ' ', ' by ': ' ', ' for ': ' '
            }
            self.escape_words = ['is', 'be', 'the', 'into', 'of', 'to', 'in', 'onto',
                                'at', 'has', 'from', 'it', 'an', 'a', 'and', 'or',
                                'file', 'files', 'directory', 'directories', 'folder',
                                'command', 'output', 'input', 'pipe', 'redirect',
                                '/', '|', '>', '<', ''] + SHELL_RESERVED
        elif self.language == 'sql':
            # SQL specific configuration
            self.remove = ["how (do|can|should|would) (i|you)",
                          '[a-z ]*(possible|way|how) to ',
                          '(is there an? )?(in a )?(simple)|(easy) way( to)?|simply|easily',
                          'cant?( (i)|(you)|(we))?',
                          '(using|with|in) (sql|mysql|postgresql|sqlite|database)']
            self.replace = {
                ' an?[ .]': ' ', ' the ': ' ', ' a ': ' ',
                ' in ': ' ', ' of ': ' ', ' to ': ' ', ' from ': ' ',
                ' with ': ' ', ' by ': ' ', ' for ': ' '
            }
            self.escape_words = ['is', 'be', 'the', 'into', 'of', 'to', 'in', 'onto',
                                'at', 'has', 'from', 'it', 'an', 'a', 'and', 'or',
                                'table', 'tables', 'column', 'columns', 'row', 'rows',
                                'query', 'database', 'record', 'records', 'field',
                                '/', ''] + SQL_RESERVED
        else:  # python (default)
            self.remove = ["is there (a|any)?", 'how (do|can|should|would) (i|you)',
                          '(programmatic|pythonic)(ally)?', '(with )?(in )?python',
                          '[a-z ]*(possible|way|how) to ',
                          '(is there an? )?(in a )?(simple)|(easy) way( to)?|simply|easily',
                          'cant?( (i)|(you)|(we))?']
            self.replace = {' an?[ .]': ' ', 'dictionary': 'dict', ' the ': ' '}
            self.escape_words = ['is', 'be', 'the', 'into', 'of', 'to', 'in', 'onto',
                                'at', 'has', 'from', 'it', 'an', 'a', 'and', 'method',
                                'tuple', 'list', 'dictionary', 'function', 'string',
                                '/', 'or', 'xor', ''] + PYTHON_RESERVED

    def _get_nlp(self):
        """Lazy load spaCy"""
        if self.nlp is None:
            try:
                self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
            except:
                import subprocess
                subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
                self.nlp = spacy.load("en_core_web_sm", disable=["ner"])
        return self.nlp

    def stdz_intent(self, intent: str) -> Tuple[str, Dict]:
        """
        Standardize intent - MAIN PARSING FUNCTION
        Extracts variables/identifiers and creates slot map.
        """
        if not intent or not intent.strip():
            return intent, {}

        og_intent = intent
        nlp = self._get_nlp()
        doc = nlp(intent)
        slot_map = {}

        # Find all matches
        quote_matches = [x for x in QUOTED_STRING_RE.findall(intent)]
        bracket_matches = [x for x in BRACKET_STRING_RE.findall(intent)]

        all_matches = [match[0] + match[1] + match[0] for match in quote_matches] + bracket_matches

        # Number matches from NLP
        num_matches = [t.text for t in doc if t.pos_ == 'NUM']

        # Language-specific patterns
        if self.language == 'assembly':
            math_matches = [x.group() for x in MATH_EXP.finditer(intent)
                          if not check_if_tagged(all_matches, x.group())
                          and x.group() not in self.escape_words]
            func_matches = [x for x in FUNC_NAME.findall(intent)
                          if not check_if_tagged(all_matches, x)
                          and x not in self.escape_words]
            byte_matches = [x for x in BYTE_ARRAY.findall(intent)
                          if not check_if_tagged(all_matches, x)
                          and x not in self.escape_words]
            all_matches += math_matches + func_matches + byte_matches
        else:
            math_matches, func_matches, byte_matches = [], [], []

        # CamelCase and underscore matches
        camel_case_matches = [x for x in CAMEL_CASE.findall(intent)
                             if not check_if_tagged(all_matches, x)
                             and x not in self.escape_words]
        underscore_matches = [x for x in UNDERSCORED_TOKENS.findall(intent)
                             if not check_if_tagged(all_matches, x)
                             and x not in self.escape_words]

        all_matches += camel_case_matches + underscore_matches

        # Build new_matches based on language
        if self.language == 'assembly':
            new_matches = camel_case_matches + underscore_matches + func_matches + math_matches + byte_matches

            # Hex tokens for assembly
            hex_matches = [x for x in HEX_TOKENS.findall(intent)
                          if not check_if_tagged(all_matches, x)]
            if len(hex_matches) < 3 and ',' not in intent:
                for h in hex_matches:
                    if h not in all_matches:
                        all_matches.append(h)
                        new_matches.append(h)
            elif ',' in intent and len(hex_matches) >= 1:
                hex_array = ''.join([x for x in HEX_ARRAY.findall(intent)
                                    if not check_if_tagged(all_matches, x)])
                if hex_array:
                    all_matches.append(hex_array)
                    new_matches.append(hex_array)
        elif self.language == 'shell':
            # Shell-specific patterns: paths, flags, environment variables
            new_matches = camel_case_matches + underscore_matches
            
            # Match paths like /home/user, ./file, ~/dir
            path_pattern = re.compile(r'(?:~|\.)?/[\w\-\./]+')
            path_matches = [x.group() for x in path_pattern.finditer(intent)
                          if not check_if_tagged(all_matches, x.group())
                          and x.group() not in self.escape_words]
            new_matches += path_matches
            all_matches += path_matches
            
            # Match environment variables $VAR, ${VAR}
            env_pattern = re.compile(r'\$\{?\w+\}?')
            env_matches = [x.group() for x in env_pattern.finditer(intent)
                         if not check_if_tagged(all_matches, x.group())
                         and x.group() not in self.escape_words]
            new_matches += env_matches
            all_matches += env_matches
            
        elif self.language == 'sql':
            # SQL-specific patterns: table.column, @variables, #temp_tables
            new_matches = camel_case_matches + underscore_matches
            
            # Match table.column patterns
            qualified_pattern = re.compile(r'\w+\.\w+')
            qualified_matches = [x.group() for x in qualified_pattern.finditer(intent)
                               if not check_if_tagged(all_matches, x.group())
                               and x.group() not in self.escape_words]
            new_matches += qualified_matches
            all_matches += qualified_matches
            
            # Match SQL variables @var, #temp
            sql_var_pattern = re.compile(r'[@#]\w+')
            sql_var_matches = [x.group() for x in sql_var_pattern.finditer(intent)
                              if not check_if_tagged(all_matches, x.group())
                              and x.group() not in self.escape_words]
            new_matches += sql_var_matches
            all_matches += sql_var_matches
        else:
            # Python (default)
            new_matches = camel_case_matches + underscore_matches

        # Not in lexicon (OOV words)
        try:
            from nltk.corpus import wordnet as wn
            not_lexicon = [t.text for t in doc if len(wn.synsets(t.text)) == 0
                          and not check_if_tagged(all_matches, t.text)
                          and t.pos_ not in ['PUNCT', 'NUM']
                          and t.text not in self.escape_words]
            all_matches += not_lexicon
            new_matches += not_lexicon
        except:
            pass

        # Process quote matches
        for match in quote_matches:
            match_str = match[0] + match[1] + match[0]
            if match_str not in slot_map:
                var_num = get_var_num(og_intent, all_matches, match_str)
                slot_map[match_str] = f"var{var_num}"
                # Escape special chars for regex
                escaped = re.escape(match_str)
                try:
                    intent = re.sub(escaped, slot_map[match_str], intent)
                except:
                    intent = intent.replace(match_str, slot_map[match_str])

        # Process bracket matches
        for match in bracket_matches:
            if match not in slot_map:
                var_num = get_var_num(og_intent, all_matches, match)
                slot_map[match] = f"var{var_num}"
                try:
                    intent = re.sub(r'\[' + re.escape(match) + r'\]',
                                   f' [{slot_map[match]}]', intent)
                except:
                    pass

        # Process new matches (identifiers)
        for match in new_matches:
            if match not in slot_map and f"'{match}'" not in slot_map and f'"{match}"' not in slot_map:
                var_num = get_var_num(og_intent, all_matches, match)
                slot_map[match] = f"var{var_num}"

                # Replace in intent
                try:
                    if match in intent:
                        # Try word boundary replacement first
                        intent = re.sub(r'\b' + re.escape(match) + r'\b',
                                       slot_map[match], intent)
                except:
                    intent = intent.replace(match, slot_map[match])

        return intent, slot_map

    def canonicalize_code(self, code: str, slot_map: Dict) -> str:
        """
        Canonicalize code using slot map.
        Uses AST for Python, regex for Assembly/Shell/SQL.
        """
        if not code or not slot_map:
            return code

        canonical_code = code

        # Clean up spaces based on language
        if self.language in ('assembly', 'shell', 'sql'):
            canonical_code = re.sub(r'(?<=[\(\[]) ', '', canonical_code)
            canonical_code = re.sub(r' (?=[:,!?\]\(\)])', '', canonical_code)
        else:  # python
            canonical_code = re.sub(r'(?<=[\(\[\.]) ', '', canonical_code)
            canonical_code = re.sub(r' (?=[:\.,!?\]\(\)])', '', canonical_code)

        # Replace using slot map
        for slot_name, slot_info in slot_map.items():
            if slot_name in canonical_code:
                escaped_name = re.escape(slot_name)

                # Various replacement patterns
                patterns = [
                    (r'\b' + escaped_name + r'\b', slot_info),
                    (r' ' + escaped_name + r' ', ' ' + slot_info + ' '),
                    (r'\[' + escaped_name + r'\]', '[' + slot_info + ']'),
                    (r'\(' + escaped_name + r'\)', '(' + slot_info + ')'),
                    (r'\{' + escaped_name + r'\}', '{' + slot_info + '}'),
                    (r"'" + escaped_name + r"'", "'" + slot_info + "'"),
                    (r'"' + escaped_name + r'"', '"' + slot_info + '"'),
                ]

                for pattern, replacement in patterns:
                    try:
                        canonical_code = re.sub(pattern, replacement, canonical_code)
                    except:
                        pass

                # Direct replacement as fallback
                canonical_code = canonical_code.replace(slot_name, slot_info)

        # AST parsing for Python only (Shell/SQL/Assembly use regex-based)
        if self.language == 'python' and '\\x' not in canonical_code:
            try:
                string2slot = {x[0]: x[1] for x in slot_map.items()}
                py_ast = ast.parse(canonical_code)
                replace_strings_in_ast(py_ast, string2slot)
                import astor
                canonical_code = astor.to_source(py_ast)
            except:
                pass  # Keep regex-based result

        return canonical_code.strip()

    def decanonicalize_code(self, code: str, slot_map: Dict) -> str:
        """
        Restore original code from template using slot map.
        """
        if not code or not slot_map:
            return code

        raw_code = code

        # Try AST restoration for Python only
        if self.language == 'python':
            try:
                slot2string = {v: k for k, v in slot_map.items()}
                py_ast = ast.parse(code)
                replace_strings_in_ast(py_ast, slot2string)
                import astor
                raw_code = astor.to_source(py_ast)
            except:
                pass

        # Regex-based restoration
        for slot_name, slot_info in slot_map.items():
            if slot_info in raw_code:
                escaped_info = re.escape(slot_info)

                patterns = [
                    (r'\b' + escaped_info + r'\b', slot_name),
                    (r' ' + escaped_info + r' ', ' ' + slot_name + ' '),
                    (r' ' + escaped_info, ' ' + slot_name),
                    (r'\[' + escaped_info + r'\]', '[' + slot_name + ']'),
                    (r'\(' + escaped_info + r'\)', '(' + slot_name + ')'),
                    (r'\{' + escaped_info + r'\}', '{' + slot_name + '}'),
                ]

                for pattern, replacement in patterns:
                    try:
                        raw_code = re.sub(pattern, replacement, raw_code)
                    except:
                        pass

                # Direct replacement
                raw_code = raw_code.replace(slot_info, slot_name)

        # Clean up spaces based on language
        if self.language in ('assembly', 'shell', 'sql'):
            raw_code = re.sub(r'(?<=[\(\[]) ', '', raw_code)
            raw_code = re.sub(r' (?=[:,!?\]\(\)])', '', raw_code)
        else:  # python
            raw_code = re.sub(r'(?<=[\(\[\.\<\>\%]) ', '', raw_code)
            raw_code = re.sub(r' (?=[:\.,!?\]\(\)\<\>\%])', '', raw_code)
            raw_code = re.sub(r'! (?=[\=])', '!', raw_code)

        return raw_code.strip()

    def clean_intent(self, intent: str) -> str:
        """Clean and normalize intent text."""
        # Apply remove patterns
        for pattern in self.remove:
            try:
                intent = re.sub(pattern, '', intent, flags=re.IGNORECASE)
            except:
                pass

        # Apply replace patterns
        for pattern, replacement in self.replace.items():
            try:
                intent = re.sub(pattern, replacement, intent)
            except:
                intent = intent.replace(pattern, replacement)

        # Clean extra spaces
        intent = re.sub(r' +', ' ', intent)

        return intent.strip()


# ============================================================================
# WRAPPER CLASS FOR EASY USE
# ============================================================================
class TemplateParser:
    """
    Wrapper class compatible with existing code.
    """
    def __init__(self, language='assembly'):
        self.canonical = Canonical(language)
        self.language = language

    def parse(self, text: str) -> Tuple[str, Dict]:
        """Parse text and return template + slot map"""
        if not text or not text.strip():
            return text, {}

        try:
            template, slot_map = self.canonical.stdz_intent(text)
            template = self.canonical.clean_intent(template)
            return template, slot_map
        except Exception as e:
            return text, {}

    def canonicalize_code(self, code: str, slot_map: Dict) -> str:
        """Convert raw code to template code"""
        return self.canonical.canonicalize_code(code, slot_map)

    def decanonicalize_code(self, code: str, slot_map: Dict) -> str:
        """Restore template code to raw code"""
        return self.canonical.decanonicalize_code(code, slot_map)


# ============================================================================
# TEST THE PARSER
# ============================================================================
def test_parser():
    print("="*80)
    print("TESTING ADVANCED TEMPLATE PARSER")
    print("="*80)

    # Test Assembly
    print("\n--- Assembly Test ---")
    parser_asm = TemplateParser('assembly')

    test_asm = "define the _start label and jump to call_decoder"
    template, slot_map = parser_asm.parse(test_asm)
    print(f"Input:    {test_asm}")
    print(f"Template: {template}")
    print(f"Slot Map: {slot_map}")

    # Test Python
    print("\n--- Python Test ---")
    parser_py = TemplateParser('python')

    test_py = "get the value under the 'CONTENT_TYPE' key of environ dictionary"
    template, slot_map = parser_py.parse(test_py)
    print(f"Input:    {test_py}")
    print(f"Template: {template}")
    print(f"Slot Map: {slot_map}")

    # Test code canonicalization
    print("\n--- Code Canonicalization Test ---")
    code = "environ.get('CONTENT_TYPE', '')"
    canonical = parser_py.canonicalize_code(code, slot_map)
    print(f"Raw Code:       {code}")
    print(f"Canonical Code: {canonical}")

    # Test decanonicalization
    restored = parser_py.decanonicalize_code(canonical, slot_map)
    print(f"Restored Code:  {restored}")

    print("\n✓ Parser tests complete!")

# Run test
test_parser()

# ============================================================================
# CELL 4: DATA LOADING (GIỮ NGUYÊN - ĐÚNG RỒI)
# ============================================================================

import pandas as pd
from transformers import RobertaTokenizerFast

tokenizer = RobertaTokenizerFast.from_pretrained('microsoft/codebert-base')

def load_and_parse_csv(csv_path, language):
    """
    Load CSV đã được parse sẵn (có columns: raw_nl, temp_nl, raw_code, temp_code)
    Không cần parse lại vì data đã có sẵn template!
    """
    if not os.path.exists(csv_path):
        print(f"⚠ {csv_path} not found")
        return []

    print(f"Loading {os.path.basename(csv_path)}...")

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ Error loading CSV: {e}")
        return []

    # Kiểm tra columns cần thiết
    required_cols = ['raw_nl', 'temp_nl', 'raw_code', 'temp_code']

    # Check if CSV đã có sẵn template columns
    has_template_cols = all(col in df.columns for col in required_cols)

    if has_template_cols:
        # CSV đã được parse sẵn - đọc trực tiếp!
        print(f"  ✓ Found pre-parsed columns: {required_cols}")

        # Drop NaN
        original_len = len(df)
        df = df.dropna(subset=required_cols)
        dropped = original_len - len(df)
        if dropped > 0:
            print(f"  Dropped {dropped} rows with NaN")

        data = []
        for idx, row in df.iterrows():
            try:
                raw_nl = str(row['raw_nl']).strip()
                temp_nl = str(row['temp_nl']).strip()
                raw_code = str(row['raw_code']).strip()
                temp_code = str(row['temp_code']).strip()

                if not raw_nl or raw_nl == 'nan':
                    continue

                # Tạo slot_map từ sự khác biệt giữa raw và temp
                slot_map = _extract_slot_map(raw_nl, temp_nl)

                data.append({
                    'raw_nl': raw_nl,
                    'temp_nl': temp_nl,
                    'raw_code': raw_code,
                    'temp_code': temp_code,
                    'slot_map': slot_map,
                    'language': language
                })
            except Exception as e:
                continue

        print(f"  ✓ Loaded {len(data)} samples")
        return data

    else:
        # CSV chưa có template - cần parse
        print(f"  Columns found: {df.columns.tolist()}")
        print(f"  ⚠ Need to parse templates...")

        # Smart column detection
        nl_col = None
        code_col = None

        for col in df.columns:
            col_lower = col.lower()
            if 'nl' in col_lower or 'text' in col_lower or 'comment' in col_lower:
                nl_col = col
                break

        for col in df.columns:
            col_lower = col.lower()
            if 'code' in col_lower:
                code_col = col
                break

        if nl_col is None or code_col is None:
            print(f"⚠ Missing columns")
            return []

        parser = TemplateParser(language)
        data = []

        for idx, row in df.iterrows():
            try:
                raw_nl = str(row[nl_col]).strip()
                raw_code = str(row[code_col]).strip()

                if not raw_nl or raw_nl == 'nan':
                    continue

                temp_nl, slot_nl = parser.parse(raw_nl)
                temp_code, slot_code = parser.parse(raw_code)
                slot_map = {**slot_nl, **slot_code}

                data.append({
                    'raw_nl': raw_nl,
                    'temp_nl': temp_nl,
                    'raw_code': raw_code,
                    'temp_code': temp_code,
                    'slot_map': slot_map,
                    'language': language
                })
            except:
                continue

        print(f"  ✓ Parsed {len(data)} samples")
        return data


def _extract_slot_map(raw_text, temp_text):
    """
    Trích xuất slot_map từ sự khác biệt giữa raw và template text.
    Ví dụ: raw='_appendfile' temp='var0' → {'_appendfile': 'var0'}
    """
    slot_map = {}

    raw_tokens = raw_text.split()
    temp_tokens = temp_text.split()

    for r_tok, t_tok in zip(raw_tokens, temp_tokens):
        if r_tok != t_tok and t_tok.startswith('var'):
            slot_map[r_tok] = t_tok

    return slot_map

# Load datasets
print("\n=== Loading Datasets ===")
asm_train = load_and_parse_csv(ASSEMBLY_TRAIN, 'assembly')
asm_dev = load_and_parse_csv(ASSEMBLY_DEV, 'assembly')
asm_test = load_and_parse_csv(ASSEMBLY_TEST, 'assembly')

py_train = load_and_parse_csv(PYTHON_TRAIN, 'python')
py_dev = load_and_parse_csv(PYTHON_DEV, 'python')
py_test = load_and_parse_csv(PYTHON_TEST, 'python')

print(f"\n✓ Assembly: {len(asm_train)} train, {len(asm_dev)} dev, {len(asm_test)} test")
print(f"✓ Python:   {len(py_train)} train, {len(py_dev)} dev, {len(py_test)} test")

# Load SQL datasets - FUTURE WORK từ bài báo
print("\n🆕 Loading SQL datasets (Future Work Extension)...")
try:
    sql_train = load_and_parse_csv(SQL_TRAIN, 'sql')
    sql_dev = load_and_parse_csv(SQL_DEV, 'sql')
    sql_test = load_and_parse_csv(SQL_TEST, 'sql')
    print(f"✓ SQL:      {len(sql_train)} train, {len(sql_dev)} dev, {len(sql_test)} test")
    use_sql = len(sql_train) > 0
except Exception as e:
    print(f"⚠ SQL dataset not found or error: {e}")
    sql_train, sql_dev, sql_test = [], [], []
    use_sql = False

# Load Shell/Bash datasets - NL2Bash data
print("\n🆕 Loading Shell/Bash datasets (NL2Bash)...")
try:
    shell_train = load_and_parse_csv(SHELL_TRAIN, 'shell')
    shell_dev = load_and_parse_csv(SHELL_DEV, 'shell')
    shell_test = load_and_parse_csv(SHELL_TEST, 'shell')
    print(f"✓ Shell:    {len(shell_train)} train, {len(shell_dev)} dev, {len(shell_test)} test")
    use_shell = len(shell_train) > 0
except Exception as e:
    print(f"⚠ Shell dataset not found or error: {e}")
    shell_train, shell_dev, shell_test = [], [], []
    use_shell = False

# Combine all datasets
full_train = asm_train + py_train
full_dev = asm_dev + py_dev
full_test = asm_test + py_test

if use_sql:
    full_train += sql_train
    full_dev += sql_dev
    full_test += sql_test

if use_shell:
    full_train += shell_train
    full_dev += shell_dev
    full_test += shell_test

# Summary
datasets_used = ["Assembly", "Python"]
if use_sql:
    datasets_used.append("SQL")
if use_shell:
    datasets_used.append("Shell")

print(f"\n✓ Total ({' + '.join(datasets_used)}): {len(full_train)} train, {len(full_dev)} dev, {len(full_test)} test")

# ============================================================================
# CELL 5: PYTORCH DATASETS (GIỮ NGUYÊN)
# ============================================================================

from torch.utils.data import Dataset

class Stage1Dataset(Dataset):
    """Dataset cho Stage 1"""
    def __init__(self, data, tokenizer, max_length, mode='raw'):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mode = mode

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        input_text = item['raw_nl'] if self.mode == 'raw' else item['temp_nl']
        output_text = item['temp_code']

        input_enc = self.tokenizer(
            input_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        output_enc = self.tokenizer(
            output_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        labels = output_enc['input_ids'].squeeze().clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': input_enc['input_ids'].squeeze(),
            'attention_mask': input_enc['attention_mask'].squeeze(),
            'labels': labels
        }

class Stage2Dataset(Dataset):
    """Dataset cho Stage 2"""
    def __init__(self, data, tokenizer, max_length):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        raw_enc = self.tokenizer(
            item['raw_nl'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        temp_enc = self.tokenizer(
            item['temp_nl'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        code_enc = self.tokenizer(
            item['temp_code'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        labels = code_enc['input_ids'].squeeze().clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'raw_input_ids': raw_enc['input_ids'].squeeze(),
            'raw_attention_mask': raw_enc['attention_mask'].squeeze(),
            'temp_input_ids': temp_enc['input_ids'].squeeze(),
            'temp_attention_mask': temp_enc['attention_mask'].squeeze(),
            'labels': labels
        }

print("✓ Datasets defined")

# ============================================================================
# CELL 6: MODEL ARCHITECTURE (GIỮ NGUYÊN - ĐÃ ĐÚNG)
# ============================================================================

import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaModel, RobertaConfig

class SemanticAttentionLayer(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        # THEO PAPER: dùng self.w parameter đơn giản
        self.w = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, all_hidden_states):
        """
        all_hidden_states: tuple of hidden states from each layer
        Returns: weighted sum of hidden states [batch, seq_len, hidden]
        """
        # Stack layers 1-12 (skip layer 0 which is embeddings)
        # Shape: [batch, num_layers, seq_len, hidden]
        stacked = torch.stack(all_hidden_states[1:], dim=1)

        # THEO PAPER: attention với self.w
        # alpha = softmax(hidden @ w) trên dim=1 (layers)
        alpha = F.softmax(torch.matmul(stacked, self.w), dim=1).unsqueeze(-1)

        # Weighted sum
        out = stacked * alpha
        out = torch.sum(out, dim=1)  # Sum over layers

        return out

class FusionLayer(nn.Module):
    """
    Fusion Layer - ĐÚNG THEO PAPER ExploitGen
    Combines raw and template encodings using 3 fusion strategies
    """
    def __init__(self, hidden_size, dropout_prob=0.1):
        super().__init__()
        # THEO PAPER: 3 fusion layers
        self.fusion1 = nn.Linear(hidden_size * 2, hidden_size)  # Concatenation
        self.fusion2 = nn.Linear(hidden_size * 2, hidden_size)  # Difference
        self.fusion3 = nn.Linear(hidden_size * 2, hidden_size)  # Element-wise product
        self.fusion_final = nn.Linear(hidden_size * 3, hidden_size)  # Final fusion
        self.dropout = nn.Dropout(dropout_prob)

    def forward(self, C_raw, C_temp):
        """
        C_raw: Raw NL encoder output [batch, seq_len, hidden] or [seq_len, batch, hidden]
        C_temp: Template encoder output (same shape)
        """
        # L2 Normalization - THEO PAPER
        C_raw_norm = F.normalize(C_raw, p=2, dim=-1)
        C_temp_norm = F.normalize(C_temp, p=2, dim=-1)

        # THEO PAPER EQUATIONS:
        # G1 = W1[C_raw; C_temp]        (Concatenation)
        # G2 = W2[C_raw; C_raw - C_temp] (Difference)
        # G3 = W3[C_raw; C_raw * C_temp] (Element-wise product)
        G1 = self.fusion1(torch.cat([C_raw_norm, C_temp_norm], dim=-1))
        G2 = self.fusion2(torch.cat([C_raw_norm, C_raw_norm - C_temp_norm], dim=-1))
        G3 = self.fusion3(torch.cat([C_raw_norm, C_raw_norm * C_temp_norm], dim=-1))

        # Final fusion with dropout
        G = self.dropout(self.fusion_final(torch.cat([G1, G2, G3], dim=-1)))

        # Residual connection - THEO PAPER
        return G + C_raw

class ExploitGenModel(nn.Module):
    """
    ExploitGen Model - ĐÚNG THEO PAPER

    Architecture:
    - Dual Encoder: raw_encoder (raw NL) + temp_encoder (template NL)
    - Layer Attention: weighted sum of all transformer layers
    - Fusion Layer: 3-way fusion (concat, diff, product)
    - Transformer Decoder with beam search
    """
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.raw_encoder = RobertaModel(config, add_pooling_layer=False)
        self.temp_encoder = RobertaModel(config, add_pooling_layer=False)

        # Layer Attention - THEO PAPER
        self.raw_semantic_attention = SemanticAttentionLayer(config.hidden_size)
        self.temp_semantic_attention = SemanticAttentionLayer(config.hidden_size)

        # Fusion Layer with dropout
        self.fusion = FusionLayer(config.hidden_size, config.hidden_dropout_prob)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.hidden_size,
            nhead=config.num_attention_heads,
            dim_feedforward=config.intermediate_size,
            dropout=config.hidden_dropout_prob,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)

        # THEO PAPER: dense + tanh trước lm_head
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.embeddings = self.raw_encoder.embeddings
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.tanh = nn.Tanh()

    def forward(self, raw_input_ids, raw_attention_mask,
                temp_input_ids, temp_attention_mask, labels=None):

        raw_outputs = self.raw_encoder(
            input_ids=raw_input_ids,
            attention_mask=raw_attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        temp_outputs = self.temp_encoder(
            input_ids=temp_input_ids,
            attention_mask=temp_attention_mask,
            output_hidden_states=True,
            return_dict=True
        )

        C_raw = self.raw_semantic_attention(raw_outputs.hidden_states)
        C_temp = self.temp_semantic_attention(temp_outputs.hidden_states)

        C_bar = self.fusion(C_raw, C_temp)

        if labels is not None:
            decoder_input_ids = labels.new_zeros(labels.shape)
            decoder_input_ids[:, 1:] = labels[:, :-1].clone()
            decoder_input_ids[:, 0] = self.config.bos_token_id

            decoder_input_ids[decoder_input_ids == -100] = self.config.pad_token_id

            tgt_emb = self.embeddings(decoder_input_ids)

            seq_len = labels.shape[1]
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(labels.device)
            memory_key_padding_mask = (1 - raw_attention_mask).bool()

            decoder_output = self.decoder(
                tgt=tgt_emb,
                memory=C_bar,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=memory_key_padding_mask
            )

            # THEO PAPER: dense + tanh trước lm_head
            hidden_states = self.tanh(self.dense(decoder_output))
            logits = self.lm_head(self.dropout(hidden_states))

            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, self.config.vocab_size), labels.view(-1))

            return {'loss': loss, 'logits': logits}
        else:
            return {'encoder_output': C_bar, 'attention_mask': raw_attention_mask}

    def generate(self, raw_input_ids, raw_attention_mask,
                 temp_input_ids, temp_attention_mask,
                 max_length=64, beam_size=10, device='cuda'):
        """Beam Search generation"""
        self.eval()
        batch_size = raw_input_ids.shape[0]

        with torch.no_grad():
            try:
                encoder_dict = self.forward(
                    raw_input_ids, raw_attention_mask,
                    temp_input_ids, temp_attention_mask,
                    labels=None
                )
            except Exception as e:
                print(f"Encoder error: {e}")
                return [[self.config.bos_token_id, self.config.eos_token_id]] * batch_size

            memory = encoder_dict['encoder_output']
            mem_mask = encoder_dict['attention_mask']

            results = []

            for i in range(batch_size):
                mem_i = memory[i:i+1].repeat(beam_size, 1, 1)
                mask_i = mem_mask[i:i+1].repeat(beam_size, 1)

                beams = [([self.config.bos_token_id], 0.0)]
                completed = []

                for step in range(max_length):
                    if len(completed) >= beam_size:
                        break

                    candidates = []

                    for seq, score in beams:
                        if seq[-1] == self.config.eos_token_id:
                            completed.append((seq, score))
                            continue

                        try:
                            dec_input = torch.tensor([seq], device=device)
                            tgt_emb = self.embeddings(dec_input)

                            tgt_len = dec_input.shape[1]
                            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len).to(device)
                            mem_key_pad = (1 - mask_i[:1]).bool()

                            dec_out = self.decoder(
                                tgt=tgt_emb,
                                memory=mem_i[:1],
                                tgt_mask=tgt_mask,
                                memory_key_padding_mask=mem_key_pad
                            )

                            # THEO PAPER: dense + tanh trước lm_head
                            hidden_states = self.tanh(self.dense(dec_out[:, -1, :]))
                            logits = self.lm_head(hidden_states)
                            log_probs = F.log_softmax(logits, dim=-1)

                            top_log_probs, top_ids = torch.topk(log_probs[0], beam_size)

                            for j in range(beam_size):
                                new_seq = seq + [top_ids[j].item()]
                                new_score = score + top_log_probs[j].item()
                                candidates.append((new_seq, new_score))

                        except Exception as e:
                            candidates.append((seq + [self.config.eos_token_id], score))

                    candidates = sorted(candidates, key=lambda x: x[1], reverse=True)
                    beams = candidates[:beam_size]

                if completed:
                    best_seq = max(completed, key=lambda x: x[1])[0]
                elif beams:
                    best_seq = beams[0][0]
                else:
                    best_seq = [self.config.bos_token_id, self.config.eos_token_id]

                results.append(best_seq)

            return results

print("✓ Model architecture defined")

# ============================================================================
# CELL 7: DAPT - Domain-Adaptive Pre-training
# ============================================================================

# ⭐ TÙY CHỌN: Set True để bắt buộc train lại, False để dùng model cũ nếu có
FORCE_RETRAIN_DAPT = True

if not FORCE_RETRAIN_DAPT and os.path.exists(OUTPUT_DAPT) and os.path.exists(os.path.join(OUTPUT_DAPT, 'config.json')):
    print("\n" + "="*80)
    print("✓ DAPT MODEL ALREADY TRAINED - SKIPPING")
    print("="*80)
    print(f"Found at: {OUTPUT_DAPT}")
    print("Set FORCE_RETRAIN_DAPT=True to retrain")
    print("="*80)
    dapt_path = OUTPUT_DAPT
else:
    from transformers import RobertaForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
    from datasets import Dataset as HFDataset
    from tqdm import tqdm

    def run_dapt():
        print("\n" + "="*80)
        print("STAGE: DAPT - Domain-Adaptive Pre-training")
        if FORCE_RETRAIN_DAPT:
            print("⚠ Force Retrain Mode: ON")
        print("="*80)

        # Load tất cả 3 file SPoC
        spoc_files = [SPOC_TRAIN, SPOC_EVAL, SPOC_TEST]
        all_dfs = []

        for spoc_file in spoc_files:
            if os.path.exists(spoc_file):
                print(f"Loading {os.path.basename(spoc_file)}...")
                try:
                    df = pd.read_csv(spoc_file, sep='\t')
                    all_dfs.append(df)
                    print(f"  ✓ {len(df)} samples")
                except Exception as e:
                    print(f"  ⚠ Error: {e}")
            else:
                print(f"⚠ {spoc_file} not found")

        if not all_dfs:
            print("⚠ No SPoC files found, skipping DAPT")
            return None

        # Combine all dataframes
        df = pd.concat(all_dfs, ignore_index=True)
        print(f"\n✓ Total SPoC samples: {len(df)}")

        # SPoC format: text, code, workerid, probid, subid, line, indent
        if 'text' in df.columns and 'code' in df.columns:
            nl_col, code_col = 'text', 'code'
        elif 'nl' in df.columns and 'code' in df.columns:
            nl_col, code_col = 'nl', 'code'
        else:
            print(f"⚠ Unknown columns: {df.columns.tolist()}")
            return None

        print(f"Using columns: nl='{nl_col}', code='{code_col}'")

        df = df.dropna(subset=[nl_col, code_col])

        texts = []
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing SPoC"):
            nl = str(row[nl_col]).strip()
            code = str(row[code_col]).strip()
            combined = f"{nl} {tokenizer.sep_token} {code}"
            texts.append(combined)

        print(f"✓ {len(texts)} samples")

        dataset = HFDataset.from_dict({"text": texts})

        def tokenize_fn(examples):
            return tokenizer(
                examples["text"],
                max_length=128,
                padding='max_length',
                truncation=True
            )

        tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

        model = RobertaForMaskedLM.from_pretrained('microsoft/codebert-base')

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=0.15
        )

        training_args = TrainingArguments(
            output_dir=OUTPUT_DAPT,
            overwrite_output_dir=True,
            num_train_epochs=CONFIG['dapt_epochs'],
            per_device_train_batch_size=CONFIG['dapt_batch_size'],
            max_steps=CONFIG['dapt_max_steps'],
            save_steps=10000,
            save_total_limit=1,
            learning_rate=CONFIG['dapt_lr'],
            weight_decay=0.01,
            warmup_steps=1000,
            logging_steps=500,
            fp16=True,
            dataloader_num_workers=0,
            report_to='none'
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=tokenized
        )

        print("Training DAPT...")
        trainer.train()

        trainer.save_model(OUTPUT_DAPT)
        tokenizer.save_pretrained(OUTPUT_DAPT)
        print(f"✓ DAPT saved to {OUTPUT_DAPT}")

        return OUTPUT_DAPT

    dapt_path = run_dapt()

# ============================================================================
# CELL 8: TAPT - ⭐ ĐÃ TỐI ƯU (5 EPOCHS)
# ============================================================================

# ⭐ TÙY CHỌN: Set True để bắt buộc train lại
FORCE_RETRAIN_TAPT = True

if not FORCE_RETRAIN_TAPT and os.path.exists(OUTPUT_TAPT) and os.path.exists(os.path.join(OUTPUT_TAPT, 'config.json')):
    print("\n" + "="*80)
    print("✓ TAPT MODEL ALREADY TRAINED - SKIPPING")
    print("="*80)
    print(f"Found at: {OUTPUT_TAPT}")
    print("Set FORCE_RETRAIN_TAPT=True to retrain")
    print("="*80)
    tapt_path = OUTPUT_TAPT

    print(f"\nReloading tokenizer from {tapt_path}...")
    from transformers import RobertaTokenizerFast
    tokenizer = RobertaTokenizerFast.from_pretrained(tapt_path)
    print(f"✓ Tokenizer vocab size: {len(tokenizer)}")
else:
    from transformers import RobertaForMaskedLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
    from datasets import Dataset as HFDataset

    def run_tapt():
        print("\n" + "="*80)
        print("STAGE: TAPT - Task-Adaptive Pre-training")
        print("⭐ OPTIMIZED: 5 epochs với LR 3e-5")
        if FORCE_RETRAIN_TAPT:
            print("⚠ Force Retrain Mode: ON")
        print("="*80)

        if dapt_path and os.path.exists(dapt_path):
            print("Loading from DAPT model...")
            base_path = dapt_path
        else:
            print("Loading base CodeBERT...")
            base_path = 'microsoft/codebert-base'

        all_data = full_train + full_dev

        texts = []
        for item in tqdm(all_data, desc="Creating TAPT data"):
            texts.append(f"{item['raw_nl']} {tokenizer.sep_token} {item['raw_code']}")
            texts.append(f"{item['raw_nl']} {tokenizer.sep_token} {item['temp_code']}")
            texts.append(f"{item['temp_nl']} {tokenizer.sep_token} {item['temp_code']}")

        print(f"✓ {len(texts)} TAPT samples")

        dataset = HFDataset.from_dict({"text": texts})

        def tokenize_fn(examples):
            return tokenizer(
                examples["text"],
                max_length=128,
                padding='max_length',
                truncation=True
            )

        tokenized = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

        model = RobertaForMaskedLM.from_pretrained(base_path)

        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=True,
            mlm_probability=0.15
        )

        training_args = TrainingArguments(
            output_dir=OUTPUT_TAPT,
            overwrite_output_dir=True,
            num_train_epochs=CONFIG['tapt_epochs'],  # 5 epochs
            per_device_train_batch_size=CONFIG['tapt_batch_size'],
            save_steps=5000,
            save_total_limit=1,
            learning_rate=CONFIG['tapt_lr'],  # 3e-5
            weight_decay=0.01,
            warmup_steps=500,
            logging_steps=200,
            fp16=True,
            dataloader_num_workers=0,
            report_to='none',
            remove_unused_columns=False
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=tokenized
        )

        print("Training TAPT...")
        trainer.train()

        trainer.save_model(OUTPUT_TAPT)
        tokenizer.save_pretrained(OUTPUT_TAPT)
        print(f"✓ FG-CodeBERT saved to {OUTPUT_TAPT}")

        return OUTPUT_TAPT

    tapt_path = run_tapt()

    if tapt_path and os.path.exists(tapt_path):
        print(f"\nReloading tokenizer from {tapt_path}...")
        from transformers import RobertaTokenizerFast
        tokenizer = RobertaTokenizerFast.from_pretrained(tapt_path)
        print(f"✓ Tokenizer vocab size: {len(tokenizer)}")

# ============================================================================
# CELL 9: STAGE 1 RAW ENCODER - ⭐ THÊM METRICS TRACKING
# ============================================================================

from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

def train_stage1_encoder(mode='raw'):
    """
    ⭐ FIXED: Thêm Train/Val Accuracy tracking
    """
    print("\n" + "="*80)
    print(f"STAGE 1: Training {mode.upper()} Encoder")
    print(f"⭐ With accuracy tracking: 5 epochs, patience=3")
    print("="*80)

    if tapt_path and os.path.exists(tapt_path):
        config = RobertaConfig.from_pretrained(tapt_path)
        encoder = RobertaModel.from_pretrained(tapt_path, config=config)
    else:
        config = RobertaConfig.from_pretrained('microsoft/codebert-base')
        encoder = RobertaModel.from_pretrained('microsoft/codebert-base', config=config)

    config.bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    config.eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id
    config.pad_token_id = tokenizer.pad_token_id
    config.vocab_size = len(tokenizer)

    print(f"\n=== Stage 1 Vocab Check ===")
    print(f"  Encoder vocab:    {encoder.config.vocab_size}")
    print(f"  Tokenizer vocab:  {len(tokenizer)}")
    print(f"  Embedding size:   {encoder.embeddings.word_embeddings.num_embeddings}")

    if encoder.embeddings.word_embeddings.num_embeddings != len(tokenizer):
        print(f"  ⚠ Mismatch! Resizing...")
        encoder.resize_token_embeddings(len(tokenizer))
        print(f"  ✓ Resized to {len(tokenizer)}")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # Simple Seq2Seq
    class SimpleSeq2Seq(nn.Module):
        def __init__(self, encoder, config):
            super().__init__()
            self.encoder = encoder
            self.config = config

            decoder_layer = nn.TransformerDecoderLayer(
                d_model=config.hidden_size,
                nhead=config.num_attention_heads,
                dim_feedforward=config.intermediate_size,
                dropout=config.hidden_dropout_prob,
                batch_first=True
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)
            # THEO PAPER: dense + tanh trước lm_head
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
            self.embeddings = encoder.embeddings
            self.dropout = nn.Dropout(config.hidden_dropout_prob)
            self.tanh = nn.Tanh()

        def forward(self, input_ids, attention_mask, labels):
            encoder_outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True
            )
            memory = encoder_outputs.last_hidden_state

            decoder_input_ids = labels.new_zeros(labels.shape)
            decoder_input_ids[:, 1:] = labels[:, :-1].clone()
            decoder_input_ids[:, 0] = self.config.bos_token_id
            decoder_input_ids[decoder_input_ids == -100] = self.config.pad_token_id

            tgt_emb = self.embeddings(decoder_input_ids)

            seq_len = labels.shape[1]
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(labels.device)
            memory_key_padding_mask = (1 - attention_mask).bool()

            decoder_output = self.decoder(
                tgt=tgt_emb,
                memory=memory,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=memory_key_padding_mask
            )

            # THEO PAPER: dense + tanh trước lm_head
            hidden_states = self.tanh(self.dense(decoder_output))
            logits = self.lm_head(self.dropout(hidden_states))

            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, self.config.vocab_size), labels.view(-1))

            return loss, logits

    model = SimpleSeq2Seq(encoder, config).to(device)

    # Dataset
    train_dataset = Stage1Dataset(full_train, tokenizer, CONFIG['max_length'], mode=mode)
    dev_dataset = Stage1Dataset(full_dev, tokenizer, CONFIG['max_length'], mode=mode)

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['stage1_batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=CONFIG['stage1_batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )

    optimizer = AdamW(model.parameters(), lr=CONFIG['stage1_lr'], weight_decay=0.01)

    num_training_steps = len(train_loader) * CONFIG['stage1_epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=500,
        num_training_steps=num_training_steps
    )

    scaler = GradScaler()

    best_dev_loss = float('inf')
    patience_counter = 0

    for epoch in range(CONFIG['stage1_epochs']):
        # === TRAINING ===
        model.train()
        epoch_loss = 0
        train_correct = 0
        train_total = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['stage1_epochs']} [Train]")

        for batch in progress:
            batch = {k: v.to(device) for k, v in batch.items()}

            with autocast():
                loss, logits = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    labels=batch['labels']
                )

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            scheduler.step()

            epoch_loss += loss.item()

            # ⭐ Track token-level accuracy
            with torch.no_grad():
                predictions = logits.argmax(dim=-1)
                mask = batch['labels'] != -100
                correct = (predictions == batch['labels']) & mask
                train_correct += correct.sum().item()
                train_total += mask.sum().item()

            current_acc = train_correct / train_total * 100 if train_total > 0 else 0
            progress.set_postfix({
                'loss': f"{loss.item():.4f}",
                'acc': f"{current_acc:.1f}%"
            })

        avg_train_loss = epoch_loss / len(train_loader)
        train_accuracy = train_correct / train_total * 100 if train_total > 0 else 0

        # === VALIDATION ===
        model.eval()
        dev_loss = 0
        dev_correct = 0
        dev_total = 0

        with torch.no_grad():
            for batch in tqdm(dev_loader, desc=f"Epoch {epoch+1} [Dev]"):
                batch = {k: v.to(device) for k, v in batch.items()}

                with autocast():
                    loss, logits = model(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        labels=batch['labels']
                    )

                dev_loss += loss.item()

                predictions = logits.argmax(dim=-1)
                mask = batch['labels'] != -100
                correct = (predictions == batch['labels']) & mask
                dev_correct += correct.sum().item()
                dev_total += mask.sum().item()

        avg_dev_loss = dev_loss / len(dev_loader)
        dev_accuracy = dev_correct / dev_total * 100 if dev_total > 0 else 0

        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%")
        print(f"  Dev Loss:   {avg_dev_loss:.4f}, Dev Acc:   {dev_accuracy:.2f}%")

        # === EARLY STOPPING ===
        if avg_dev_loss < best_dev_loss:
            best_dev_loss = avg_dev_loss
            patience_counter = 0
            output_path = OUTPUT_STAGE1_RAW if mode == 'raw' else OUTPUT_STAGE1_TEMP
            model.encoder.save_pretrained(output_path)
            print(f"  ✓ Best model saved (dev_loss: {best_dev_loss:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠ No improvement ({patience_counter}/{CONFIG['stage1_patience']})")

            if patience_counter >= CONFIG['stage1_patience']:
                print("  → Early stopping!")
                break

    output_path = OUTPUT_STAGE1_RAW if mode == 'raw' else OUTPUT_STAGE1_TEMP
    tokenizer.save_pretrained(output_path)
    print(f"\n✓ {mode.upper()} Encoder saved to {output_path}")

    return output_path

raw_encoder_path = train_stage1_encoder(mode='raw')

# ============================================================================
# CELL 10: STAGE 1 TEMP ENCODER
# ============================================================================

temp_encoder_path = train_stage1_encoder(mode='temp')

# ============================================================================
# CELL 11: STAGE 2 FULL MODEL - ⭐ TỐI ƯU (15 EPOCHS)
# ============================================================================

def train_stage2():
    """
    ⭐ OPTIMIZED: 15 epochs với LR 2e-5, patience=5
    """
    print("\n" + "="*80)
    print("STAGE 2: Training Full ExploitGen Model")
    print("⭐ OPTIMIZED: 15 epochs, LR 2e-5, patience=5")
    print("="*80)

    raw_encoder_path = OUTPUT_STAGE1_RAW
    temp_encoder_path = OUTPUT_STAGE1_TEMP

    if not os.path.exists(os.path.join(raw_encoder_path, 'config.json')):
        raise FileNotFoundError(f"❌ Raw Encoder not found at {raw_encoder_path}")

    if not os.path.exists(os.path.join(temp_encoder_path, 'config.json')):
        raise FileNotFoundError(f"❌ Temp Encoder not found at {temp_encoder_path}")

    print(f"✓ Raw Encoder found:  {raw_encoder_path}")
    print(f"✓ Temp Encoder found: {temp_encoder_path}")

    if os.path.exists(OUTPUT_TAPT):
        config = RobertaConfig.from_pretrained(OUTPUT_TAPT)
    else:
        config = RobertaConfig.from_pretrained('microsoft/codebert-base')

    config.bos_token_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    config.eos_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id
    config.pad_token_id = tokenizer.pad_token_id
    config.vocab_size = len(tokenizer)

    model = ExploitGenModel(config)

    print("\nLoading pre-trained encoders...")
    model.raw_encoder = RobertaModel.from_pretrained(raw_encoder_path, config=config)
    model.embeddings = model.raw_encoder.embeddings
    model.temp_encoder = RobertaModel.from_pretrained(temp_encoder_path, config=config)

    if model.raw_encoder.embeddings.word_embeddings.num_embeddings != len(tokenizer):
        model.raw_encoder.resize_token_embeddings(len(tokenizer))
        model.embeddings = model.raw_encoder.embeddings

    if model.temp_encoder.embeddings.word_embeddings.num_embeddings != len(tokenizer):
        model.temp_encoder.resize_token_embeddings(len(tokenizer))

    if model.lm_head.out_features != len(tokenizer):
        model.lm_head = nn.Linear(config.hidden_size, len(tokenizer), bias=False)

    model.to(device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    train_dataset = Stage2Dataset(full_train, tokenizer, CONFIG['max_length'])
    dev_dataset = Stage2Dataset(full_dev, tokenizer, CONFIG['max_length'])

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['stage2_batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=CONFIG['stage2_batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True
    )

    optimizer = AdamW(model.parameters(), lr=CONFIG['stage2_lr'], weight_decay=0.01)

    num_training_steps = len(train_loader) * CONFIG['stage2_epochs'] // CONFIG['gradient_accumulation_steps']
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=500,
        num_training_steps=num_training_steps
    )

    scaler = GradScaler()

    best_dev_loss = float('inf')
    patience_counter = 0

    for epoch in range(CONFIG['stage2_epochs']):
        # === TRAINING ===
        model.train()
        epoch_loss = 0
        train_correct = 0
        train_total = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{CONFIG['stage2_epochs']} [Train]")

        optimizer.zero_grad()

        for step, batch in enumerate(progress):
            batch = {k: v.to(device) for k, v in batch.items()}

            with autocast():
                outputs = model(
                    raw_input_ids=batch['raw_input_ids'],
                    raw_attention_mask=batch['raw_attention_mask'],
                    temp_input_ids=batch['temp_input_ids'],
                    temp_attention_mask=batch['temp_attention_mask'],
                    labels=batch['labels']
                )
                loss = outputs['loss'] / CONFIG['gradient_accumulation_steps']

            scaler.scale(loss).backward()

            if (step + 1) % CONFIG['gradient_accumulation_steps'] == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            epoch_loss += loss.item() * CONFIG['gradient_accumulation_steps']

            # Track accuracy
            with torch.no_grad():
                logits = outputs['logits']
                predictions = logits.argmax(dim=-1)
                mask = batch['labels'] != -100
                correct = (predictions == batch['labels']) & mask
                train_correct += correct.sum().item()
                train_total += mask.sum().item()

            current_acc = train_correct / train_total * 100 if train_total > 0 else 0
            progress.set_postfix({
                'loss': f"{loss.item() * CONFIG['gradient_accumulation_steps']:.4f}",
                'acc': f"{current_acc:.1f}%"
            })

        avg_train_loss = epoch_loss / len(train_loader)
        train_accuracy = train_correct / train_total * 100 if train_total > 0 else 0

        # === VALIDATION ===
        model.eval()
        dev_loss = 0
        dev_correct = 0
        dev_total = 0

        with torch.no_grad():
            for batch in tqdm(dev_loader, desc=f"Epoch {epoch+1} [Dev]"):
                batch = {k: v.to(device) for k, v in batch.items()}

                with autocast():
                    outputs = model(
                        raw_input_ids=batch['raw_input_ids'],
                        raw_attention_mask=batch['raw_attention_mask'],
                        temp_input_ids=batch['temp_input_ids'],
                        temp_attention_mask=batch['temp_attention_mask'],
                        labels=batch['labels']
                    )

                dev_loss += outputs['loss'].item()

                logits = outputs['logits']
                predictions = logits.argmax(dim=-1)
                mask = batch['labels'] != -100
                correct = (predictions == batch['labels']) & mask
                dev_correct += correct.sum().item()
                dev_total += mask.sum().item()

        avg_dev_loss = dev_loss / len(dev_loader)
        dev_accuracy = dev_correct / dev_total * 100 if dev_total > 0 else 0

        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%")
        print(f"  Dev Loss:   {avg_dev_loss:.4f}, Dev Acc:   {dev_accuracy:.2f}%")

        # === EARLY STOPPING ===
        if avg_dev_loss < best_dev_loss:
            best_dev_loss = avg_dev_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(OUTPUT_FINAL, 'model.pt'))
            config.save_pretrained(OUTPUT_FINAL)
            tokenizer.save_pretrained(OUTPUT_FINAL)
            print(f"  ✓ Best model saved (dev_loss: {best_dev_loss:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠ No improvement ({patience_counter}/{CONFIG['stage2_patience']})")

            if patience_counter >= CONFIG['stage2_patience']:
                print("  → Early stopping!")
                break

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n✓ Final model saved to {OUTPUT_FINAL}")

    model.load_state_dict(torch.load(os.path.join(OUTPUT_FINAL, 'model.pt')))

    return model

final_model = train_stage2()

# ============================================================================
# CELL 12: EVALUATION - ⭐ FIXED RESTORATION LOGIC
# ============================================================================

import nltk
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from collections import defaultdict

def safe_restore_v2(template_code: str, slot_map: Dict[str, str]) -> str:
    """
    ⭐ FIXED: Restore với word boundary + sort DESC

    Tránh var1 match trong var10
    """
    if not template_code or not slot_map:
        return template_code if template_code else ""

    reverse_map = {placeholder: original for original, placeholder in slot_map.items()}

    # ⭐ Sort DESC theo số (var10 → var1 → var0)
    def extract_var_num(var_str):
        match = re.search(r'var(\d+)', var_str)
        return int(match.group(1)) if match else -1

    sorted_vars = sorted(
        reverse_map.keys(),
        key=extract_var_num,
        reverse=True
    )

    restored = template_code

    for placeholder in sorted_vars:
        original = reverse_map[placeholder]

        # ⭐ Dùng word boundary
        pattern = r'\b' + re.escape(placeholder) + r'\b'

        try:
            restored = re.sub(pattern, original, restored)
        except:
            restored = restored.replace(placeholder, original)

    return restored

def evaluate_model_v2(model, test_data, language_name):
    """
    ⭐ FIXED: Evaluation với restoration logic đúng + error analysis
    """
    print(f"\n{'='*80}")
    print(f"EVALUATING {language_name.upper()} - {len(test_data)} samples")
    print('='*80)

    model.eval()

    all_predictions = []
    all_references = []
    all_template_codes = []

    exact_matches = 0
    token_correct = 0
    token_total = 0
    generation_errors = 0

    error_types = defaultdict(int)

    parser = TemplateParser(language_name.lower())

    progress = tqdm(test_data, desc=f"Eval {language_name}")

    for idx, item in enumerate(progress):
        raw_nl = item['raw_nl']
        temp_nl = item['temp_nl']
        reference = item['raw_code']
        slot_map = item['slot_map']

        try:
            raw_enc = tokenizer(
                raw_nl,
                max_length=CONFIG['max_length'],
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(device)

            temp_enc = tokenizer(
                temp_nl,
                max_length=CONFIG['max_length'],
                padding='max_length',
                truncation=True,
                return_tensors='pt'
            ).to(device)

            with torch.no_grad():
                generated_ids = model.generate(
                    raw_input_ids=raw_enc['input_ids'],
                    raw_attention_mask=raw_enc['attention_mask'],
                    temp_input_ids=temp_enc['input_ids'],
                    temp_attention_mask=temp_enc['attention_mask'],
                    max_length=CONFIG['max_length'],
                    beam_size=CONFIG['beam_size'],
                    device=device
                )

            if isinstance(generated_ids, list) and len(generated_ids) > 0:
                template_code = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            else:
                template_code = ""
                error_types['decode_failed'] += 1

            all_template_codes.append(template_code)

            # ⭐ Dùng restoration logic đã fix
            final_code = safe_restore_v2(template_code, slot_map)

        except Exception as e:
            generation_errors += 1
            error_types['generation_error'] += 1
            final_code = ""

            if generation_errors <= 5:
                print(f"\n⚠ Error at sample {idx}: {str(e)[:100]}")

        all_predictions.append(final_code)
        all_references.append(reference)

        # Exact Match
        pred_normalized = ' '.join(final_code.strip().split())
        ref_normalized = ' '.join(reference.strip().split())

        if pred_normalized == ref_normalized:
            exact_matches += 1
        else:
            if not final_code.strip():
                error_types['empty_prediction'] += 1
            elif len(final_code.split()) != len(reference.split()):
                error_types['length_mismatch'] += 1
            else:
                error_types['content_mismatch'] += 1

        # Token accuracy
        pred_tokens = final_code.split()
        ref_tokens = reference.split()

        for p, r in zip(pred_tokens, ref_tokens):
            if p == r:
                token_correct += 1
            token_total += 1

        current_acc = (exact_matches / (idx + 1)) * 100
        progress.set_postfix({'Acc': f'{current_acc:.1f}%'})

    # ═══════════════════════════════════════════════════════
    # METRICS
    # ═══════════════════════════════════════════════════════

    print(f"\n{'─'*80}")
    print("Computing metrics...")

    # BLEU-4
    refs_formatted = [[ref.split()] for ref in all_references]
    preds_formatted = [pred.split() if pred.strip() else ['<empty>'] for pred in all_predictions]

    smoothing = SmoothingFunction().method1

    try:
        bleu4 = corpus_bleu(
            refs_formatted,
            preds_formatted,
            smoothing_function=smoothing
        ) * 100
    except Exception as e:
        print(f"⚠ BLEU error: {e}")
        bleu4 = 0.0

    # ROUGE-W - ĐÚNG THEO PAPER (thay vì ROUGE-L)
    rouge_w_scores = []

    for pred, ref in zip(all_predictions, all_references):
        try:
            pred_tokens = pred.strip().split()
            ref_tokens = ref.strip().split()

            if not pred_tokens and not ref_tokens:
                rouge_w_scores.append(1.0)
            elif not pred_tokens or not ref_tokens:
                rouge_w_scores.append(0.0)
            else:
                # WLCS calculation - THEO PAPER
                m, n = len(ref_tokens), len(pred_tokens)
                weight = 1.2  # Paper default

                c = np.zeros((m + 1, n + 1))
                w = np.zeros((m + 1, n + 1))

                for i in range(1, m + 1):
                    for j in range(1, n + 1):
                        if ref_tokens[i-1] == pred_tokens[j-1]:
                            k = w[i-1][j-1]
                            c[i][j] = c[i-1][j-1] + (k + 1) ** weight - k ** weight
                            w[i][j] = k + 1
                        else:
                            if c[i-1][j] > c[i][j-1]:
                                c[i][j] = c[i-1][j]
                            else:
                                c[i][j] = c[i][j-1]
                            w[i][j] = 0

                wlcs_score = c[m][n]

                # F-score calculation
                def f_inv(x, w):
                    return x ** (1.0 / w) if x > 0 else 0

                r_wlcs = f_inv(wlcs_score, weight) / m if m > 0 else 0
                p_wlcs = f_inv(wlcs_score, weight) / n if n > 0 else 0

                if p_wlcs + r_wlcs > 0:
                    f_wlcs = 2 * p_wlcs * r_wlcs / (p_wlcs + r_wlcs)
                else:
                    f_wlcs = 0.0

                rouge_w_scores.append(f_wlcs)
        except:
            rouge_w_scores.append(0.0)

    rouge_w = np.mean(rouge_w_scores) * 100 if rouge_w_scores else 0.0

    # Exact Match
    accuracy = (exact_matches / len(test_data)) * 100

    # Token accuracy
    token_accuracy = (token_correct / token_total * 100) if token_total > 0 else 0.0

    # ═══════════════════════════════════════════════════════
    # RESULTS
    # ═══════════════════════════════════════════════════════

    print(f"\n{'='*80}")
    print(f"{language_name.upper()} RESULTS:")
    print(f"{'─'*80}")
    print(f"  BLEU-4:            {bleu4:.2f}%")
    print(f"  ROUGE-W:           {rouge_w:.2f}%")  # ĐÚNG THEO PAPER
    print(f"  Exact Match:       {accuracy:.2f}% ({exact_matches}/{len(test_data)})")
    print(f"  Token Accuracy:    {token_accuracy:.2f}%")
    print(f"{'─'*80}")
    print(f"  Generation Errors: {generation_errors}")

    if error_types:
        print(f"\n  Error Breakdown:")
        for error_type, count in sorted(error_types.items(), key=lambda x: x[1], reverse=True):
            print(f"    - {error_type}: {count}")

    print('='*80)

    # ═══════════════════════════════════════════════════════
    # SAMPLE OUTPUTS
    # ═══════════════════════════════════════════════════════

    print(f"\n{'='*80}")
    print("SAMPLE OUTPUTS")
    print('='*80)

    correct_samples = []
    incorrect_samples = []

    for i, (pred, ref, nl) in enumerate(zip(all_predictions, all_references, test_data)):
        pred_norm = ' '.join(pred.strip().split())
        ref_norm = ' '.join(ref.strip().split())

        sample = {
            'idx': i,
            'nl': nl['raw_nl'],
            'pred': pred,
            'ref': ref,
            'match': pred_norm == ref_norm
        }

        if sample['match']:
            correct_samples.append(sample)
        else:
            incorrect_samples.append(sample)

    print(f"\n✓ CORRECT ({len(correct_samples)}):")
    print('─'*80)
    for sample in correct_samples[:5]:
        print(f"\n[{sample['idx']}] {sample['nl'][:60]}...")
        print(f"  → {sample['pred'][:60]}...")

    print(f"\n✗ INCORRECT ({len(incorrect_samples)}):")
    print('─'*80)
    for sample in incorrect_samples[:5]:
        print(f"\n[{sample['idx']}] {sample['nl'][:60]}...")
        print(f"  Expected: {sample['ref'][:60]}...")
        print(f"  Got:      {sample['pred'][:60]}...")

    return {
        'bleu4': bleu4,
        'rouge_w': rouge_w,
        'accuracy': accuracy,
        'token_accuracy': token_accuracy,
        'predictions': all_predictions,
        'references': all_references,
        'template_codes': all_template_codes,
        'error_types': dict(error_types)
    }

# ============================================================================
# RUN EVALUATION
# ============================================================================

print("\n" + "="*80)
print("STARTING COMPREHENSIVE EVALUATION")
print("="*80)

python_results = evaluate_model_v2(final_model, py_test, 'Python')
assembly_results = evaluate_model_v2(final_model, asm_test, 'Assembly')

# Evaluate Shell if data exists
if use_shell and len(shell_test) > 0:
    shell_results = evaluate_model_v2(final_model, shell_test, 'Shell')
else:
    shell_results = None
    print("\n⚠ Shell test data not available, skipping Shell evaluation")

# Evaluate SQL if data exists
if use_sql and len(sql_test) > 0:
    sql_results = evaluate_model_v2(final_model, sql_test, 'SQL')
else:
    sql_results = None
    print("\n⚠ SQL test data not available, skipping SQL evaluation")

print("\n✓ Evaluation complete!")

# ============================================================================
# ROUGE-W IMPLEMENTATION (Weighted Longest Common Subsequence)
# ============================================================================

import numpy as np
from typing import List, Tuple

def wlcs(X: List[str], Y: List[str], weight: float = 1.2) -> Tuple[float, np.ndarray]:
    """
    Weighted Longest Common Subsequence

    Args:
        X: Reference tokens
        Y: Hypothesis tokens
        weight: Weight factor (default 1.2 as in paper)

    Returns:
        WLCS score and the c-table
    """
    m, n = len(X), len(Y)

    # c[i][j] = WLCS score between X[:i] and Y[:j]
    c = np.zeros((m + 1, n + 1))
    # w[i][j] = length of consecutive matches ending at (i, j)
    w = np.zeros((m + 1, n + 1))

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if X[i-1] == Y[j-1]:
                k = w[i-1][j-1]
                c[i][j] = c[i-1][j-1] + (k + 1) ** weight - k ** weight
                w[i][j] = k + 1
            else:
                if c[i-1][j] > c[i][j-1]:
                    c[i][j] = c[i-1][j]
                    w[i][j] = 0
                else:
                    c[i][j] = c[i][j-1]
                    w[i][j] = 0

    return c[m][n], c


def rouge_w_sentence_level(hypothesis: List[str], reference: List[str],
                           weight: float = 1.2) -> Tuple[float, float, float]:
    """
    Calculate ROUGE-W (Weighted ROUGE) at sentence level.

    Args:
        hypothesis: List of predicted tokens
        reference: List of reference tokens
        weight: Weight factor

    Returns:
        (precision, recall, f1_score)
    """
    if not hypothesis or not reference:
        return 0.0, 0.0, 0.0

    wlcs_score, _ = wlcs(reference, hypothesis, weight)

    m = len(reference)
    n = len(hypothesis)

    # Inverse weight function
    def f_inv(x, w):
        if x == 0:
            return 0
        return x ** (1.0 / w)

    # Recall: how much of reference is covered
    r_wlcs = f_inv(wlcs_score, weight) / m if m > 0 else 0

    # Precision: how much of hypothesis is correct
    p_wlcs = f_inv(wlcs_score, weight) / n if n > 0 else 0

    # F1 score
    beta = 1.0  # Equal weight for precision and recall
    if p_wlcs + r_wlcs > 0:
        f_wlcs = (1 + beta**2) * p_wlcs * r_wlcs / (r_wlcs + beta**2 * p_wlcs)
    else:
        f_wlcs = 0.0

    return p_wlcs, r_wlcs, f_wlcs


def calculate_rouge_w(predictions: List[str], references: List[str]) -> dict:
    """
    Calculate ROUGE-W scores for a list of predictions and references.

    Returns:
        Dictionary with precision, recall, f1 scores
    """
    precisions = []
    recalls = []
    f1_scores = []

    for pred, ref in zip(predictions, references):
        # Tokenize
        pred_tokens = pred.strip().split()
        ref_tokens = ref.strip().split()

        p, r, f1 = rouge_w_sentence_level(pred_tokens, ref_tokens)
        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f1)

    return {
        'rouge_w_precision': np.mean(precisions) * 100,
        'rouge_w_recall': np.mean(recalls) * 100,
        'rouge_w_f1': np.mean(f1_scores) * 100
    }


# ============================================================================
# IMPROVED EVALUATION FUNCTION WITH ROUGE-W
# ============================================================================

def evaluate_single(prediction: str, ground_truth: str) -> Tuple[float, float]:
    """Evaluate single prediction"""
    gt_tokens = ground_truth.strip().split()
    pred_tokens = prediction.strip().split()

    # Exact match
    exact_match = float(prediction.strip() == ground_truth.strip())

    # ROUGE-W
    _, _, rouge_w = rouge_w_sentence_level(pred_tokens, gt_tokens)

    return exact_match, rouge_w


def evaluate_list(predictions: List[str], ground_truths: List[str]) -> dict:
    """
    Evaluate list of predictions - COMPATIBLE WITH ORIGINAL PAPER

    Returns:
        Dictionary with 'acc' and 'rouge-w' keys (same as paper)
    """
    exact_match_scores = []
    rouge_scores = []

    for pred, gt in zip(predictions, ground_truths):
        em, rouge = evaluate_single(pred, gt)
        exact_match_scores.append(em)
        rouge_scores.append(rouge)

    return {
        "acc": np.mean(exact_match_scores) * 100,
        "rouge-w": np.mean(rouge_scores) * 100
    }


# Test ROUGE-W
def test_rouge_w():
    print("="*60)
    print("TESTING ROUGE-W IMPLEMENTATION")
    print("="*60)

    # Test cases
    test_cases = [
        ("the cat sat on mat", "the cat sat on the mat"),
        ("hello world", "hello world"),
        ("def var0 ( )", "def func ( )"),
        ("eax ebx ecx", "eax ebx ecx edx"),
    ]

    for pred, ref in test_cases:
        pred_tokens = pred.split()
        ref_tokens = ref.split()
        p, r, f1 = rouge_w_sentence_level(pred_tokens, ref_tokens)
        print(f"\nPred: '{pred}'")
        print(f"Ref:  '{ref}'")
        print(f"ROUGE-W: P={p:.3f}, R={r:.3f}, F1={f1:.3f}")

    print("\n✓ ROUGE-W tests complete!")

test_rouge_w()

# ============================================================================
# CELL 13: VISUALIZATION
# ============================================================================

import matplotlib.pyplot as plt

PAPER_RESULTS = {
    'Python': {'BLEU-4': 91.27, 'ROUGE-W': 75.68, 'Accuracy': 70.93},
    'Assembly': {'BLEU-4': 88.70, 'ROUGE-W': 74.25, 'Accuracy': 66.89}
}

# Build YOUR_RESULTS dynamically including Shell and SQL
YOUR_RESULTS = {
    'Python': {
        'BLEU-4': python_results['bleu4'],
        'ROUGE-W': python_results['rouge_w'],
        'Accuracy': python_results['accuracy']
    },
    'Assembly': {
        'BLEU-4': assembly_results['bleu4'],
        'ROUGE-W': assembly_results['rouge_w'],
        'Accuracy': assembly_results['accuracy']
    }
}

# Add Shell results if available
if shell_results is not None:
    YOUR_RESULTS['Shell'] = {
        'BLEU-4': shell_results['bleu4'],
        'ROUGE-W': shell_results['rouge_w'],
        'Accuracy': shell_results['accuracy']
    }

# Add SQL results if available
if sql_results is not None:
    YOUR_RESULTS['SQL'] = {
        'BLEU-4': sql_results['bleu4'],
        'ROUGE-W': sql_results['rouge_w'],
        'Accuracy': sql_results['accuracy']
    }

# Determine languages to plot
languages = ['Python', 'Assembly']
if shell_results is not None:
    languages.append('Shell')
if sql_results is not None:
    languages.append('SQL')

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 6))
x = np.arange(len(languages))
width = 0.35

# Get values - Paper has no baseline for Shell/SQL (use 0 or skip)
paper_bleu = [PAPER_RESULTS.get(lang, {}).get('BLEU-4', 0) for lang in languages]
your_bleu = [YOUR_RESULTS[lang]['BLEU-4'] for lang in languages]
paper_rouge = [PAPER_RESULTS.get(lang, {}).get('ROUGE-W', 0) for lang in languages]
your_rouge = [YOUR_RESULTS[lang]['ROUGE-W'] for lang in languages]
paper_acc = [PAPER_RESULTS.get(lang, {}).get('Accuracy', 0) for lang in languages]
your_acc = [YOUR_RESULTS[lang]['Accuracy'] for lang in languages]

# BLEU-4
bars1 = ax1.bar(x - width/2, paper_bleu, width, label='Paper (baseline)', color='#2ecc71')
bars2 = ax1.bar(x + width/2, your_bleu, width, label='Your Result', color='#3498db')
ax1.set_ylabel('BLEU-4 (%)', fontsize=12)
ax1.set_title('BLEU-4 Comparison', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(languages)
ax1.legend()
ax1.grid(axis='y', alpha=0.3)

# ROUGE-W
bars3 = ax2.bar(x - width/2, paper_rouge, width, label='Paper (baseline)', color='#e74c3c')
bars4 = ax2.bar(x + width/2, your_rouge, width, label='Your Result', color='#f1c40f')
ax2.set_ylabel('ROUGE-W (%)', fontsize=12)
ax2.set_title('ROUGE-W Comparison', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(languages)
ax2.legend()
ax2.grid(axis='y', alpha=0.3)

# Exact Match
bars5 = ax3.bar(x - width/2, paper_acc, width, label='Paper (baseline)', color='#9b59b6')
bars6 = ax3.bar(x + width/2, your_acc, width, label='Your Result', color='#1abc9c')
ax3.set_ylabel('Exact Match (%)', fontsize=12)
ax3.set_title('Exact Match Comparison', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(languages)
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# Add value labels
for ax, bar_group1, bar_group2 in [(ax1, bars1, bars2), (ax2, bars3, bars4), (ax3, bars5, bars6)]:
    for bars in [bar_group1, bar_group2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('comparison_results_fixed.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Chart saved as 'comparison_results_fixed.png'")

# ═══════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════

print("\n" + "="*80)
print("FINAL SUMMARY - FIXED VERSION")
print("="*80)

for lang in ['Python', 'Assembly']:
    print(f"\n{lang}:")
    print(f"  Paper:  BLEU-4={PAPER_RESULTS[lang]['BLEU-4']:.2f}%, Accuracy={PAPER_RESULTS[lang]['Accuracy']:.2f}%")
    print(f"  Yours:  BLEU-4={YOUR_RESULTS[lang]['BLEU-4']:.2f}%, Accuracy={YOUR_RESULTS[lang]['Accuracy']:.2f}%")
    delta_bleu = YOUR_RESULTS[lang]['BLEU-4'] - PAPER_RESULTS[lang]['BLEU-4']
    delta_acc = YOUR_RESULTS[lang]['Accuracy'] - PAPER_RESULTS[lang]['Accuracy']
    print(f"  Delta:  BLEU-4={delta_bleu:+.2f}%, Accuracy={delta_acc:+.2f}%")

# Print Shell results if available
if shell_results is not None:
    print(f"\nShell (NL2Bash - Extension):")
    print(f"  BLEU-4:      {shell_results['bleu4']:.2f}%")
    print(f"  ROUGE-W:     {shell_results['rouge_w']:.2f}%")
    print(f"  Accuracy:    {shell_results['accuracy']:.2f}%")

# Print SQL results if available
if sql_results is not None:
    print(f"\nSQL (Extension):")
    print(f"  BLEU-4:      {sql_results['bleu4']:.2f}%")
    print(f"  ROUGE-W:     {sql_results['rouge_w']:.2f}%")
    print(f"  Accuracy:    {sql_results['accuracy']:.2f}%")

print("\n" + "="*80)
print("✅ TRAINING COMPLETE - FIXED VERSION!")
print("="*80)
print("\nKey improvements:")
print("1. ✓ Template Parser fixed (byte strings, regex order)")
print("2. ✓ Restoration logic fixed (word boundary, DESC sort)")
print("3. ✓ Metrics tracking added (Train/Val Accuracy)")
print("4. ✓ Hyperparameters optimized (TAPT 5, Stage2 15 epochs)")
print("5. ✓ Early stopping implemented (patience monitoring)")
print("6. ✓ Extended to Shell/Bash (NL2Bash) and SQL datasets")
print("\nExpected improvement: +15-25% BLEU-4, +20-30% Exact Match")
print("="*80)

# ============================================================================
# CELL 14: SAVE DETAILED RESULTS
# ============================================================================

python_df = pd.DataFrame({
    'Input_NL': [item['raw_nl'] for item in py_test],
    'Reference': python_results['references'],
    'Prediction': python_results['predictions'],
    'Template': python_results['template_codes'],
    'Match': [ref.strip() == pred.strip() for ref, pred in zip(python_results['references'], python_results['predictions'])]
})
python_df.to_csv('python_results_fixed.csv', index=False)

assembly_df = pd.DataFrame({
    'Input_NL': [item['raw_nl'] for item in asm_test],
    'Reference': assembly_results['references'],
    'Prediction': assembly_results['predictions'],
    'Template': assembly_results['template_codes'],
    'Match': [ref.strip() == pred.strip() for ref, pred in zip(assembly_results['references'], assembly_results['predictions'])]
})
assembly_df.to_csv('assembly_results_fixed.csv', index=False)

print("\n✓ Detailed results saved:")
print("  - python_results_fixed.csv")
print("  - assembly_results_fixed.csv")

# Save Shell results if available
if shell_results is not None:
    shell_df = pd.DataFrame({
        'Input_NL': [item['raw_nl'] for item in shell_test],
        'Reference': shell_results['references'],
        'Prediction': shell_results['predictions'],
        'Template': shell_results['template_codes'],
        'Match': [ref.strip() == pred.strip() for ref, pred in zip(shell_results['references'], shell_results['predictions'])]
    })
    shell_df.to_csv('shell_results_fixed.csv', index=False)
    print("  - shell_results_fixed.csv")

# Save SQL results if available
if sql_results is not None:
    sql_df = pd.DataFrame({
        'Input_NL': [item['raw_nl'] for item in sql_test],
        'Reference': sql_results['references'],
        'Prediction': sql_results['predictions'],
        'Template': sql_results['template_codes'],
        'Match': [ref.strip() == pred.strip() for ref, pred in zip(sql_results['references'], sql_results['predictions'])]
    })
    sql_df.to_csv('sql_results_fixed.csv', index=False)
    print("  - sql_results_fixed.csv")

print("\n" + "="*80)
print("🎉 ALL DONE! Check the CSV files for detailed analysis.")
print("="*80)