"""
ROUGE-W (Weighted Longest Common Subsequence) implementation
Based on the ROUGE metric for evaluating text generation quality
"""

import numpy as np


def wlcs(x, y, weight_func=None):
    """
    Calculate weighted longest common subsequence (WLCS)
    
    Args:
        x: list of tokens (hypothesis)
        y: list of tokens (reference)
        weight_func: function to calculate weight (default: sqrt)
    
    Returns:
        WLCS score
    """
    if weight_func is None:
        weight_func = lambda n: np.sqrt(n)
    
    m = len(x)
    n = len(y)
    
    # Initialize WLCS matrix
    c = np.zeros((m + 1, n + 1))
    w = np.zeros((m + 1, n + 1))
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                k = w[i-1][j-1]
                c[i][j] = c[i-1][j-1] + weight_func(k + 1) - weight_func(k)
                w[i][j] = k + 1
            else:
                if c[i-1][j] > c[i][j-1]:
                    c[i][j] = c[i-1][j]
                    w[i][j] = 0
                else:
                    c[i][j] = c[i][j-1]
                    w[i][j] = 0
    
    return c[m][n]


def rouge_w_sentence_level(hypothesis, reference, weight_func=None, alpha=1.0):
    """
    Calculate ROUGE-W score at sentence level
    
    Args:
        hypothesis: list of tokens (predicted)
        reference: list of tokens (ground truth)
        weight_func: weight function (default: sqrt)
        alpha: parameter for F-measure (default: 1.0 for balanced F1)
    
    Returns:
        tuple: (precision, recall, f_score)
    """
    if weight_func is None:
        weight_func = lambda n: np.sqrt(n)
    
    # Handle empty sequences
    if len(hypothesis) == 0 or len(reference) == 0:
        return 0.0, 0.0, 0.0
    
    # Calculate WLCS
    wlcs_score = wlcs(hypothesis, reference, weight_func)
    
    # Calculate weighted lengths
    m = len(hypothesis)
    n = len(reference)
    
    # For weighted metric, we use the sum of weights
    # Assuming consecutive matches, max weight would be sqrt(m) or sqrt(n)
    # Simplified: use the WLCS score normalized by lengths
    
    # ROUGE-W Recall: WLCS(X,Y) / f(length(Y))
    recall = wlcs_score / weight_func(n) if n > 0 else 0.0
    
    # ROUGE-W Precision: WLCS(X,Y) / f(length(X))
    precision = wlcs_score / weight_func(m) if m > 0 else 0.0
    
    # F-measure
    if precision + recall > 0:
        f_score = ((1 + alpha**2) * precision * recall) / (alpha**2 * precision + recall)
    else:
        f_score = 0.0
    
    return precision, recall, f_score


# Alternative simpler implementation using standard LCS
def lcs_length(x, y):
    """Calculate longest common subsequence length"""
    m, n = len(x), len(y)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if x[i-1] == y[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    
    return dp[m][n]


def rouge_l_sentence_level(hypothesis, reference):
    """
    Calculate ROUGE-L score (standard LCS-based)
    
    Args:
        hypothesis: list of tokens
        reference: list of tokens
    
    Returns:
        tuple: (precision, recall, f_score)
    """
    if len(hypothesis) == 0 or len(reference) == 0:
        return 0.0, 0.0, 0.0
    
    lcs = lcs_length(hypothesis, reference)
    
    precision = lcs / len(hypothesis) if len(hypothesis) > 0 else 0.0
    recall = lcs / len(reference) if len(reference) > 0 else 0.0
    
    if precision + recall > 0:
        f_score = (2 * precision * recall) / (precision + recall)
    else:
        f_score = 0.0
    
    return precision, recall, f_score
