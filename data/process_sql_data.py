"""
SQL Data Processing for ExploitGen
Theo phương pháp của bài báo: Template Canonicalization

Usage:
    python process_sql_data.py --input spider.json --output sql_processed/
"""

import os
import re
import json
import pandas as pd
import spacy
from typing import Dict, Tuple, List
from collections import OrderedDict
import argparse

# ============================================================================
# SQL RESERVED WORDS - THEO PHƯƠNG PHÁP CỦA BÀI BÁO
# ============================================================================

SQL_RESERVED = [
    # SQL Keywords
    'select', 'from', 'where', 'join', 'inner', 'left', 'right', 'outer', 'full',
    'on', 'using', 'and', 'or', 'not', 'in', 'between', 'like', 'is', 'null',
    'group', 'by', 'having', 'order', 'asc', 'desc', 'limit', 'offset',
    'insert', 'into', 'values', 'update', 'set', 'delete', 'create', 'table',
    'alter', 'drop', 'index', 'view', 'database', 'schema',
    'as', 'distinct', 'all', 'exists', 'case', 'when', 'then', 'else', 'end',
    'union', 'intersect', 'except', 'with', 'recursive',
    
    # Aggregate functions
    'count', 'sum', 'avg', 'min', 'max', 'stddev', 'variance',
    
    # Data types
    'int', 'integer', 'varchar', 'char', 'text', 'date', 'time', 'timestamp',
    'boolean', 'float', 'double', 'decimal', 'numeric',
    
    # Common words
    'table', 'column', 'row', 'value', 'field', 'record', 'data', 'result',
    'query', 'statement', 'clause', 'condition', 'expression'
]

# Question words and common NL words - KHÔNG CANONICALIZE (theo paper)
NL_ESCAPE_WORDS = [
    # Question words
    'how', 'what', 'which', 'where', 'when', 'who', 'why', 'whose',
    # Articles
    'the', 'a', 'an',
    # Prepositions
    'of', 'in', 'on', 'at', 'to', 'from', 'with', 'by', 'for', 'about',
    'into', 'through', 'during', 'before', 'after', 'above', 'below',
    # Verbs kept in NL
    'list', 'show', 'find', 'get', 'give', 'return', 'display', 'print',
    'count', 'calculate', 'compute', 'sort', 'order', 'group',
    # Conjunctions
    'and', 'or', 'but', 'if', 'than', 'that', 'which',
    # Other common words
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'do', 'does', 'did',
    'all', 'each', 'every', 'any', 'some', 'no', 'none',
    'many', 'much', 'more', 'most', 'few', 'less', 'least',
    'first', 'last', 'only', 'same', 'different', 'other',
    'number', 'total', 'average', 'maximum', 'minimum',
    'names', 'name', 'id', 'ids', 'type', 'types'
]

# ============================================================================
# REGEX PATTERNS - THEO OURCANONICAL.PY GỐC
# ============================================================================

QUOTED_STRING_RE = re.compile(r"(?P<quote>[`'\"])(?P<string>.*?)(?P=quote)")
TABLE_ALIAS_RE = re.compile(r'\b([a-z_]\w*)\s+(?:AS\s+)?([a-z_]\w*)\b', re.IGNORECASE)
COLUMN_NAME_RE = re.compile(r'\b([a-z_]\w*)\.([a-z_]\w*)\b', re.IGNORECASE)  # table.column
IDENTIFIER_RE = re.compile(r'\b[a-z_]\w*\b', re.IGNORECASE)

# ============================================================================
# SQL CANONICAL CLASS - THEO PAPER EXPLOITGEN
# ============================================================================

class SQLCanonical:
    """
    SQL Template Parser - Áp dụng phương pháp của ExploitGen
    
    Tương tự OurCanonical.py nhưng dành riêng cho SQL:
    1. Extract table names, column names, aliases
    2. Replace với var0, var1, var2...
    3. Tạo slot_map để mapping
    """
    
    def __init__(self):
        self.nlp = None
        self.reserved_words = SQL_RESERVED
        
        # Escape words - không canonicalize (bao gồm cả từ ngữ pháp thông thường)
        self.escape_words = SQL_RESERVED + NL_ESCAPE_WORDS
    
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
        Standardize natural language description
        THEO PAPER: Extract identifiers và replace bằng var0, var1...
        """
        if not intent or not intent.strip():
            return intent, {}
        
        og_intent = intent
        nlp = self._get_nlp()
        doc = nlp(intent)
        slot_map = {}
        
        # Find quoted strings (table names, column names trong NL)
        quote_matches = [x for x in QUOTED_STRING_RE.findall(intent)]
        all_matches = [match[0] + match[1] + match[0] for match in quote_matches]
        
        # Find identifiers (table/column names được mention trong NL)
        identifier_matches = []
        for token in doc:
            if (token.text.lower() not in self.escape_words and 
                token.pos_ in ['NOUN', 'PROPN'] and
                '_' in token.text or token.text[0].isupper()):
                identifier_matches.append(token.text)
        
        all_matches += identifier_matches
        
        # Process quoted strings
        var_num = 0
        for match in quote_matches:
            match_str = match[0] + match[1] + match[0]
            if match_str not in slot_map:
                slot_map[match_str] = f"var{var_num}"
                var_num += 1
                intent = intent.replace(match_str, slot_map[match_str])
        
        # Process identifiers
        for match in identifier_matches:
            if match not in slot_map:
                slot_map[match] = f"var{var_num}"
                var_num += 1
                # Word boundary replacement
                intent = re.sub(r'\b' + re.escape(match) + r'\b', 
                              slot_map[match], intent)
        
        return intent, slot_map
    
    def canonicalize_sql(self, sql: str, slot_map: Dict = None) -> Tuple[str, Dict]:
        """
        Canonicalize SQL query
        THEO PAPER: Extract và replace table names, column names, aliases
        """
        if not sql or not sql.strip():
            return sql, {}
        
        if slot_map is None:
            slot_map = {}
        
        canonical_sql = sql
        var_num = len(slot_map)  # Continue from NL slot_map
        
        # 1. Extract quoted identifiers (backticks, double quotes)
        quote_matches = QUOTED_STRING_RE.findall(sql)
        for match in quote_matches:
            match_str = match[0] + match[1] + match[0]
            value = match[1]
            
            # Skip string literals (single quotes)
            if match[0] == "'":
                continue
            
            if value not in slot_map:
                slot_map[value] = f"var{var_num}"
                var_num += 1
            
            canonical_sql = canonical_sql.replace(match_str, slot_map[value])
        
        # 2. Extract table.column patterns
        column_matches = COLUMN_NAME_RE.findall(canonical_sql)
        for table, column in column_matches:
            # Skip if already replaced or reserved
            if table.lower() in self.reserved_words:
                continue
            
            if table not in slot_map:
                slot_map[table] = f"var{var_num}"
                var_num += 1
            
            if column not in slot_map:
                slot_map[column] = f"var{var_num}"
                var_num += 1
            
            # Replace table.column
            pattern = rf'\b{re.escape(table)}\.{re.escape(column)}\b'
            replacement = f"{slot_map[table]}.{slot_map[column]}"
            canonical_sql = re.sub(pattern, replacement, canonical_sql, flags=re.IGNORECASE)
        
        # 3. Extract standalone identifiers
        tokens = re.findall(r'\b[a-z_]\w*\b', canonical_sql, re.IGNORECASE)
        for token in tokens:
            # Skip reserved words and already replaced
            if (token.lower() in self.reserved_words or 
                token.startswith('var') or
                token in slot_map.values()):
                continue
            
            if token not in slot_map:
                slot_map[token] = f"var{var_num}"
                var_num += 1
                
                # Replace with word boundary
                canonical_sql = re.sub(
                    r'\b' + re.escape(token) + r'\b',
                    slot_map[token],
                    canonical_sql,
                    flags=re.IGNORECASE
                )
        
        return canonical_sql, slot_map
    
    def decanonicalize_sql(self, sql: str, slot_map: Dict) -> str:
        """
        Restore original SQL from template
        """
        if not sql or not slot_map:
            return sql
        
        restored = sql
        reverse_map = {v: k for k, v in slot_map.items()}
        
        # Sort DESC by var number (var10 → var1 → var0)
        def extract_var_num(var_str):
            match = re.search(r'var(\d+)', var_str)
            return int(match.group(1)) if match else -1
        
        sorted_vars = sorted(reverse_map.keys(), 
                            key=extract_var_num, 
                            reverse=True)
        
        for var in sorted_vars:
            original = reverse_map[var]
            # Word boundary replacement
            pattern = r'\b' + re.escape(var) + r'\b'
            try:
                restored = re.sub(pattern, original, restored)
            except:
                restored = restored.replace(var, original)
        
        return restored

# ============================================================================
# SPIDER DATASET PROCESSING
# ============================================================================

def process_spider_dataset(train_file: str, dev_file: str, output_dir: str, 
                          use_train_others: bool = False):
    """
    Process Spider dataset theo phương pháp của bài báo
    
    Spider format:
    {
        "db_id": "database_name",
        "question": "natural language question",
        "query": "SQL query"
    }
    
    Output format (giống assembly/python):
    CSV với 4 columns: raw_nl, temp_nl, raw_code, temp_code
    """
    print("="*80)
    print("PROCESSING SPIDER DATASET FOR EXPLOITGEN")
    print("="*80)
    
    # Load Spider data
    print(f"\nLoading training data from {train_file}...")
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    print(f"✓ Loaded {len(train_data)} training examples")
    
    # Load train_others nếu có
    if use_train_others:
        train_others_file = train_file.replace('train_spider.json', 'train_others.json')
        if os.path.exists(train_others_file):
            print(f"\nLoading additional training data from {train_others_file}...")
            with open(train_others_file, 'r', encoding='utf-8') as f:
                others_data = json.load(f)
            print(f"✓ Loaded {len(others_data)} additional examples")
            train_data.extend(others_data)
            print(f"✓ Total training examples: {len(train_data)}")
    
    print(f"\nLoading dev data from {dev_file}...")
    with open(dev_file, 'r', encoding='utf-8') as f:
        dev_data = json.load(f)
    print(f"✓ Loaded {len(dev_data)} dev examples")
    
    data = {'train': train_data, 'dev': dev_data}
    
    # Process each split
    parser = SQLCanonical()
    all_processed = {}
    
    for split_name, split_data in data.items():
        print(f"\nProcessing {split_name} split...")
        processed_data = []
        errors = 0
        
        for idx, item in enumerate(split_data):
            try:
                raw_nl = item.get('question', '').strip()
                raw_sql = item.get('query', '').strip()
                
                if not raw_nl or not raw_sql:
                    errors += 1
                    continue
                
                # Canonicalize NL
                temp_nl, slot_map_nl = parser.stdz_intent(raw_nl)
                
                # Canonicalize SQL
                temp_sql, slot_map_sql = parser.canonicalize_sql(raw_sql, slot_map_nl.copy())
                
                # Merge slot maps
                slot_map = {**slot_map_nl, **slot_map_sql}
                
                processed_data.append({
                    'raw_nl': raw_nl,
                    'temp_nl': temp_nl,
                    'raw_code': raw_sql,
                    'temp_code': temp_sql
                    # Bỏ slot_map và db_id để giống format Python/Assembly
                })
                
                # Show progress
                if (idx + 1) % 100 == 0:
                    print(f"  Processed {idx + 1}/{len(split_data)} examples...")
            
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"  ⚠ Error at index {idx}: {str(e)[:100]}")
        
        print(f"✓ Processed {len(processed_data)} examples")
        if errors > 0:
            print(f"✗ Errors: {errors}")
        
        all_processed[split_name] = pd.DataFrame(processed_data)
    
    # Save
    os.makedirs(output_dir, exist_ok=True)
    
    # Train data
    train_df = all_processed['train']
    # Split train thành train + test (90/10)
    train_size = int(len(train_df) * 0.9)
    actual_train_df = train_df[:train_size]
    test_df = train_df[train_size:]
    
    # Dev data
    dev_df = all_processed['dev']
    
    # Save CSV files
    train_path = os.path.join(output_dir, 'train.csv')
    dev_path = os.path.join(output_dir, 'dev.csv')
    test_path = os.path.join(output_dir, 'test.csv')
    
    actual_train_df.to_csv(train_path, index=False)
    dev_df.to_csv(dev_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"\n" + "="*80)
    print("SAVED FILES:")
    print("="*80)
    print(f"  Train: {train_path} ({len(actual_train_df)} examples)")
    print(f"  Dev:   {dev_path} ({len(dev_df)} examples)")
    print(f"  Test:  {test_path} ({len(test_df)} examples)")
    
    # Show samples
    print("\n" + "="*80)
    print("SAMPLE DATA")
    print("="*80)
    
    for i in range(min(3, len(actual_train_df))):
        sample = actual_train_df.iloc[i]
        print(f"\n[Sample {i+1}]")
        print(f"Raw NL:    {sample['raw_nl'][:80]}...")
        print(f"Temp NL:   {sample['temp_nl'][:80]}...")
        print(f"Raw SQL:   {sample['raw_code'][:80]}...")
        print(f"Temp SQL:  {sample['temp_code'][:80]}...")
    
    print("\n" + "="*80)
    print("✅ DONE!")
    print("="*80)

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process SQL dataset theo phương pháp ExploitGen"
    )
    parser.add_argument(
        '--train',
        type=str,
        required=True,
        help='Input train_spider.json file'
    )
    parser.add_argument(
        '--dev',
        type=str,
        required=True,
        help='Input dev.json file'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='SQL',
        help='Output directory'
    )
    parser.add_argument(
        '--use-train-others',
        action='store_true',
        help='Include train_others.json (optional)'
    )
    
    args = parser.parse_args()
    
    process_spider_dataset(
        train_file=args.train,
        dev_file=args.dev,
        output_dir=args.output,
        use_train_others=args.use_train_others
    )
