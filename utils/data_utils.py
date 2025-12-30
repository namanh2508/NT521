"""
Utility functions for reading and processing data examples
"""

import csv
import logging
from dataclasses import dataclass
from typing import List

logger = logging.getLogger(__name__)


@dataclass
class Example:
    """A single training/test example for code generation."""
    idx: int
    source: str
    similarity: str
    target: str


@dataclass
class InputFeatures:
    """A single set of features for a data example."""
    example_id: int
    source_ids: List[int]
    source_mask: List[int]
    similarity_ids: List[int]
    similarity_mask: List[int]
    target_ids: List[int]
    target_mask: List[int]


def read_examples(filename):
    """
    Read examples from CSV file
    
    Expected CSV format:
    - Column 0: raw_nl (natural language description)
    - Column 1: temp_nl (template natural language)
    - Column 2: raw_code (raw code)
    - Column 3: temp_code (template code)
    
    Args:
        filename: Path to CSV file
    
    Returns:
        List of Example objects
    """
    examples = []
    
    try:
        import pandas as pd
        df = pd.read_csv(filename)
        
        # Check which columns exist
        if 'raw_nl' in df.columns and 'temp_nl' in df.columns and 'temp_code' in df.columns:
            # Standard format with raw_nl, temp_nl, raw_code, temp_code
            for idx, row in df.iterrows():
                examples.append(Example(
                    idx=idx,
                    source=str(row['raw_nl']),
                    similarity=str(row['temp_nl']),
                    target=str(row['temp_code'])
                ))
        else:
            # Fallback: assume columns 0, 1, 2, 3
            for idx, row in df.iterrows():
                examples.append(Example(
                    idx=idx,
                    source=str(row.iloc[0]),  # raw_nl
                    similarity=str(row.iloc[1]),  # temp_nl
                    target=str(row.iloc[3])  # temp_code
                ))
                
        logger.info(f"Loaded {len(examples)} examples from {filename}")
        
    except Exception as e:
        logger.error(f"Error reading {filename}: {e}")
        raise
    
    return examples


def convert_examples_to_features(examples, tokenizer, max_source_length, max_target_length, stage='train'):
    """
    Convert examples to features for model input
    
    Args:
        examples: List of Example objects
        tokenizer: Tokenizer (RobertaTokenizer)
        max_source_length: Maximum length for source sequences
        max_target_length: Maximum length for target sequences
        stage: 'train', 'dev', or 'test'
    
    Returns:
        List of InputFeatures
    """
    features = []
    
    for example_index, example in enumerate(examples):
        # Encode source (raw natural language)
        source_tokens = tokenizer.tokenize(example.source)[:max_source_length-2]
        source_tokens = [tokenizer.cls_token] + source_tokens + [tokenizer.sep_token]
        source_ids = tokenizer.convert_tokens_to_ids(source_tokens)
        source_mask = [1] * len(source_ids)
        padding_length = max_source_length - len(source_ids)
        source_ids += [tokenizer.pad_token_id] * padding_length
        source_mask += [0] * padding_length
        
        # Encode similarity (template natural language)
        similarity_tokens = tokenizer.tokenize(example.similarity)[:max_source_length-2]
        similarity_tokens = [tokenizer.cls_token] + similarity_tokens + [tokenizer.sep_token]
        similarity_ids = tokenizer.convert_tokens_to_ids(similarity_tokens)
        similarity_mask = [1] * len(similarity_ids)
        padding_length = max_source_length - len(similarity_ids)
        similarity_ids += [tokenizer.pad_token_id] * padding_length
        similarity_mask += [0] * padding_length
        
        # Encode target (template code)
        if stage == 'test':
            target_tokens = tokenizer.tokenize("None")
        else:
            target_tokens = tokenizer.tokenize(example.target)[:max_target_length-2]
        
        target_tokens = [tokenizer.cls_token] + target_tokens + [tokenizer.sep_token]
        target_ids = tokenizer.convert_tokens_to_ids(target_tokens)
        target_mask = [1] * len(target_ids)
        padding_length = max_target_length - len(target_ids)
        target_ids += [tokenizer.pad_token_id] * padding_length
        target_mask += [0] * padding_length
        
        features.append(InputFeatures(
            example_id=example.idx,
            source_ids=source_ids,
            source_mask=source_mask,
            similarity_ids=similarity_ids,
            similarity_mask=similarity_mask,
            target_ids=target_ids,
            target_mask=target_mask
        ))
    
    logger.info(f"Converted {len(features)} examples to features")
    
    return features


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    import random
    import numpy as np
    import torch
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
