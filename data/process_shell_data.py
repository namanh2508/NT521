

import os
import re
import pandas as pd
import spacy
from typing import Dict, Tuple, List
from collections import OrderedDict
import argparse

# ============================================================================
# BASH/SHELL RESERVED WORDS - KHÔNG CANONICAL HÓA
# ============================================================================

BASH_RESERVED = [
    # Bash built-in commands
    'find', 'grep', 'awk', 'sed', 'xargs', 'sort', 'uniq', 'cut', 'head', 'tail',
    'cat', 'echo', 'printf', 'read', 'exec', 'eval', 'source', 'export', 'set',
    'unset', 'declare', 'local', 'readonly', 'shift', 'test', 'true', 'false',
    
    # Control flow
    'if', 'then', 'else', 'elif', 'fi', 'for', 'while', 'until', 'do', 'done',
    'case', 'esac', 'in', 'function', 'return', 'break', 'continue',
    
    # Operators & special
    'and', 'or', 'not', 'eq', 'ne', 'lt', 'le', 'gt', 'ge',
    
    # Common commands
    'ls', 'cd', 'pwd', 'mkdir', 'rmdir', 'rm', 'cp', 'mv', 'chmod', 'chown',
    'tar', 'gzip', 'gunzip', 'zip', 'unzip', 'wget', 'curl', 'ssh', 'scp',
    'ps', 'kill', 'top', 'df', 'du', 'free', 'mount', 'umount',
    'wc', 'diff', 'comm', 'tr', 'tee', 'touch', 'file', 'stat',
    'basename', 'dirname', 'realpath', 'readlink', 'ln', 'mktemp',
    'date', 'cal', 'time', 'sleep', 'wait', 'bg', 'fg', 'jobs', 'nohup',
    'crontab', 'at', 'batch', 'watch',
    'man', 'info', 'help', 'which', 'whereis', 'type', 'alias', 'unalias',
    'history', 'fc', 'bind', 'complete', 'compgen',
    'nl', 'od', 'hexdump', 'strings', 'rev', 'tac', 'paste', 'join', 'split',
    'rename', 'perl', 'python', 'ruby', 'bash', 'sh', 'zsh',
    
    # Find options
    'name', 'iname', 'type', 'size', 'mtime', 'atime', 'ctime', 'perm',
    'user', 'group', 'newer', 'maxdepth', 'mindepth', 'prune', 'print',
    'print0', 'exec', 'execdir', 'delete', 'empty', 'regex', 'path',
    
    # Common flags/options
    'all', 'recursive', 'verbose', 'force', 'interactive', 'preserve',
    'directory', 'file', 'files', 'directories', 'folder', 'folders',
    'line', 'lines', 'word', 'words', 'character', 'characters', 'byte', 'bytes',
    
    # Articles & prepositions (keep in NL)
    'the', 'a', 'an', 'of', 'in', 'on', 'at', 'to', 'from', 'with', 'by',
    'under', 'over', 'into', 'through', 'between', 'among', 'within',
    'each', 'every', 'all', 'any', 'some', 'no', 'none',
    'first', 'last', 'top', 'bottom', 'current', 'home', 'root',
    
    # Action verbs (keep in NL)
    'find', 'search', 'list', 'show', 'display', 'print', 'output', 'get',
    'create', 'make', 'add', 'remove', 'delete', 'copy', 'move', 'rename',
    'change', 'modify', 'update', 'replace', 'append', 'prepend', 'insert',
    'extract', 'compress', 'archive', 'download', 'upload', 'transfer',
    'run', 'execute', 'start', 'stop', 'restart', 'kill', 'terminate',
    'count', 'sort', 'filter', 'match', 'pattern', 'regex', 'regular',
    'extension', 'suffix', 'prefix', 'name', 'path', 'tree',
]

# ============================================================================
# REGEX PATTERNS FOR BASH
# ============================================================================

# Quoted strings: "string", 'string', `string`
QUOTED_STRING_RE = re.compile(r"(?P<quote>[`'\"])(?P<string>.*?)(?P=quote)")

# File paths: /path/to/file, ./relative, ~/home
FILE_PATH_RE = re.compile(r"(?:(?:\/[\w\.\-\*\?]+)+|\.\/[\w\.\-\*\?\/]+|~\/[\w\.\-\*\?\/]+)")

# File extensions: *.txt, .py, etc.
FILE_EXT_RE = re.compile(r"\*?\.[a-zA-Z0-9]+")

# Variables: $var, ${var}, $1, $@
BASH_VAR_RE = re.compile(r"\$\{?[\w@#\?\$\!\-\*]+\}?")

# IP addresses
IP_ADDR_RE = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")

# Numbers
NUMBER_RE = re.compile(r"\b\d+\b")

# Identifiers (potential file/dir names)
IDENTIFIER_RE = re.compile(r"\b[a-zA-Z_][\w\-\.]*\b")


# ============================================================================
# SHELL CANONICAL CLASS
# ============================================================================

class ShellCanonical:
    """
    Shell/Bash Template Canonicalizer
    
    Áp dụng phương pháp của ExploitGen cho Bash commands:
    1. Extract file paths, names, extensions, strings
    2. Replace với var0, var1, var2...
    3. Tạo slot_map để mapping
    """
    
    def __init__(self):
        self.nlp = None
        self.reserved_words = set(w.lower() for w in BASH_RESERVED)
        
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
    
    def _is_reserved(self, word: str) -> bool:
        """Check if word is reserved"""
        return word.lower() in self.reserved_words
    
    def _extract_quoted_strings(self, text: str) -> List[str]:
        """Extract all quoted strings"""
        matches = QUOTED_STRING_RE.findall(text)
        return [m[1] for m in matches if m[1].strip()]  # m[1] is the string content
    
    def _extract_file_paths(self, text: str) -> List[str]:
        """Extract file paths"""
        return FILE_PATH_RE.findall(text)
    
    def _extract_file_extensions(self, text: str) -> List[str]:
        """Extract file extensions"""
        matches = FILE_EXT_RE.findall(text)
        # Filter out common reserved extensions
        reserved_ext = {'.py', '.sh', '.txt', '.csv', '.json', '.xml', '.html', '.css', '.js'}
        return [m for m in matches if m.lower() not in reserved_ext]
    
    def stdz_nl(self, nl: str) -> Tuple[str, Dict]:
        """
        Standardize natural language description
        Extract quoted strings and specific identifiers
        """
        if not nl or not nl.strip():
            return nl, {}
        
        og_nl = nl
        slot_map = OrderedDict()
        var_counter = 0
        
        # 1. Extract quoted strings first
        for match in QUOTED_STRING_RE.finditer(nl):
            full_match = match.group(0)
            content = match.group('string')
            
            if content.strip() and not self._is_reserved(content):
                var_name = f"var{var_counter}"
                slot_map[var_name] = content
                # Replace full quoted string with var
                nl = nl.replace(full_match, var_name, 1)
                var_counter += 1
        
        # 2. Extract file paths
        for path in self._extract_file_paths(nl):
            if path not in slot_map.values() and not self._is_reserved(path):
                var_name = f"var{var_counter}"
                slot_map[var_name] = path
                nl = nl.replace(path, var_name, 1)
                var_counter += 1
        
        # 3. Extract specific file extensions mentioned
        ext_pattern = re.compile(r"['\"]\*?(\.[a-zA-Z0-9]+)['\"]|(?<=\s)\*?(\.[a-zA-Z0-9]+)(?=\s|$)")
        for match in ext_pattern.finditer(nl):
            ext = match.group(1) or match.group(2)
            full = match.group(0)
            if ext and ext not in slot_map.values():
                var_name = f"var{var_counter}"
                slot_map[var_name] = ext
                nl = nl.replace(full, var_name, 1)
                var_counter += 1
        
        return nl.strip(), slot_map
    
    def stdz_cmd(self, cmd: str, slot_map: Dict = None) -> Tuple[str, Dict]:
        """
        Standardize bash command
        Replace values found in slot_map, then extract remaining literals
        """
        if not cmd or not cmd.strip():
            return cmd, slot_map or {}
        
        og_cmd = cmd
        
        if slot_map is None:
            slot_map = OrderedDict()
        
        var_counter = len(slot_map)
        
        # 1. Replace values that are already in slot_map
        for var_name, value in slot_map.items():
            if value in cmd:
                cmd = cmd.replace(value, var_name)
        
        # 2. Extract remaining quoted strings
        for match in QUOTED_STRING_RE.finditer(cmd):
            full_match = match.group(0)
            content = match.group('string')
            quote = match.group('quote')
            
            # Skip if already a var
            if content.startswith('var') and content[3:].isdigit():
                continue
                
            if content.strip() and not self._is_reserved(content):
                # Check if this value is already mapped
                existing_var = None
                for var, val in slot_map.items():
                    if val == content:
                        existing_var = var
                        break
                
                if existing_var:
                    cmd = cmd.replace(full_match, f"{quote}{existing_var}{quote}", 1)
                else:
                    var_name = f"var{var_counter}"
                    slot_map[var_name] = content
                    cmd = cmd.replace(full_match, f"{quote}{var_name}{quote}", 1)
                    var_counter += 1
        
        # 3. Extract file paths not yet replaced
        for path in self._extract_file_paths(cmd):
            if path.startswith('var') and path[3:].isdigit():
                continue
            if path not in slot_map.values() and not self._is_reserved(path):
                var_name = f"var{var_counter}"
                slot_map[var_name] = path
                cmd = cmd.replace(path, var_name, 1)
                var_counter += 1
        
        return cmd.strip(), slot_map
    
    def canonicalize(self, nl: str, cmd: str) -> Tuple[str, str, str, str, Dict]:
        """
        Full canonicalization of NL-Command pair
        
        Returns:
            raw_nl, temp_nl, raw_code, temp_code, slot_map
        """
        # Standardize NL first
        temp_nl, slot_map = self.stdz_nl(nl)
        
        # Then standardize command using the same slot_map
        temp_cmd, slot_map = self.stdz_cmd(cmd, slot_map)
        
        return nl, temp_nl, cmd, temp_cmd, slot_map


# ============================================================================
# DATA PROCESSING FUNCTIONS
# ============================================================================

def load_nl2bash_data(input_dir: str, split: str) -> List[Tuple[str, str]]:
    """
    Load NL2Bash format data
    
    Args:
        input_dir: Directory containing .nl.filtered and .cm.filtered files
        split: 'train', 'dev', or 'test'
    
    Returns:
        List of (nl, cmd) tuples
    """
    nl_file = os.path.join(input_dir, f"{split}.nl.filtered")
    cm_file = os.path.join(input_dir, f"{split}.cm.filtered")
    
    if not os.path.exists(nl_file) or not os.path.exists(cm_file):
        raise FileNotFoundError(f"Missing files: {nl_file} or {cm_file}")
    
    with open(nl_file, 'r', encoding='utf-8') as f:
        nl_lines = [line.strip() for line in f.readlines()]
    
    with open(cm_file, 'r', encoding='utf-8') as f:
        cm_lines = [line.strip() for line in f.readlines()]
    
    if len(nl_lines) != len(cm_lines):
        raise ValueError(f"Mismatch: {len(nl_lines)} NL lines vs {len(cm_lines)} CM lines")
    
    return list(zip(nl_lines, cm_lines))


def process_shell_data(input_dir: str, output_dir: str):
    """
    Process Shell/Bash data từ NL2Bash format sang ExploitGen format
    """
    canonical = ShellCanonical()
    
    os.makedirs(output_dir, exist_ok=True)
    
    for split in ['train', 'dev', 'test']:
        try:
            print(f"\n{'='*60}")
            print(f"Processing {split} split...")
            
            # Load data
            data = load_nl2bash_data(input_dir, split)
            print(f"Loaded {len(data)} samples")
            
            # Process each sample
            processed = []
            for i, (nl, cmd) in enumerate(data):
                try:
                    raw_nl, temp_nl, raw_code, temp_code, slot_map = canonical.canonicalize(nl, cmd)
                    processed.append({
                        'raw_nl': raw_nl,
                        'temp_nl': temp_nl,
                        'raw_code': raw_code,
                        'temp_code': temp_code
                    })
                except Exception as e:
                    print(f"  Warning: Error processing sample {i}: {e}")
                    # Keep original if error
                    processed.append({
                        'raw_nl': nl,
                        'temp_nl': nl,
                        'raw_code': cmd,
                        'temp_code': cmd
                    })
                
                if (i + 1) % 1000 == 0:
                    print(f"  Processed {i + 1}/{len(data)} samples...")
            
            # Save to CSV
            df = pd.DataFrame(processed)
            output_file = os.path.join(output_dir, f"{split}.csv")
            df.to_csv(output_file, index=False)
            print(f"Saved {len(df)} samples to {output_file}")
            
            # Show sample
            if len(processed) > 0:
                print(f"\nSample output:")
                sample = processed[0]
                print(f"  raw_nl: {sample['raw_nl'][:80]}...")
                print(f"  temp_nl: {sample['temp_nl'][:80]}...")
                print(f"  raw_code: {sample['raw_code'][:80]}...")
                print(f"  temp_code: {sample['temp_code'][:80]}...")
                
        except FileNotFoundError as e:
            print(f"Skipping {split}: {e}")
        except Exception as e:
            print(f"Error processing {split}: {e}")
            import traceback
            traceback.print_exc()


def show_statistics(output_dir: str):
    """Show statistics of processed data"""
    print(f"\n{'='*60}")
    print("DATA STATISTICS")
    print('='*60)
    
    for split in ['train', 'dev', 'test']:
        csv_file = os.path.join(output_dir, f"{split}.csv")
        if os.path.exists(csv_file):
            df = pd.read_csv(csv_file)
            print(f"\n{split.upper()}:")
            print(f"  Total samples: {len(df)}")
            
            # Count how many have templates different from raw
            nl_templated = (df['raw_nl'] != df['temp_nl']).sum()
            code_templated = (df['raw_code'] != df['temp_code']).sum()
            print(f"  NL templated: {nl_templated} ({nl_templated/len(df)*100:.1f}%)")
            print(f"  Code templated: {code_templated} ({code_templated/len(df)*100:.1f}%)")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process Shell/Bash data for ExploitGen")
    parser.add_argument("--input_dir", type=str, default="Shell",
                        help="Input directory containing NL2Bash format files")
    parser.add_argument("--output_dir", type=str, default="Shell",
                        help="Output directory for CSV files")
    parser.add_argument("--stats_only", action="store_true",
                        help="Only show statistics of existing data")
    
    args = parser.parse_args()
    
    # Get absolute paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, args.input_dir)
    output_dir = os.path.join(script_dir, args.output_dir)
    
    if args.stats_only:
        show_statistics(output_dir)
    else:
        print("="*60)
        print("SHELL DATA PROCESSING FOR EXPLOITGEN")
        print("="*60)
        print(f"Input: {input_dir}")
        print(f"Output: {output_dir}")
        
        process_shell_data(input_dir, output_dir)
        show_statistics(output_dir)
        
        print("\n" + "="*60)
        print("DONE!")
        print("="*60)
