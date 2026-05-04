import collections
import math
from typing import Dict, Any, List

class TokenizerMetrics:
    @staticmethod
    def calculate_metrics(text: str, tokens: List[str], token_ids: List[int]) -> Dict[str, Any]:
        char_count = len(text)
        token_count = len(tokens)
        word_count = len([w for w in text.split() if w.strip()]) or 1
        
        compression_ratio = token_count / char_count if char_count > 0 else 0
        fragmentation_score = token_count / word_count if word_count > 0 else 0
        
        freq_dist = collections.Counter(tokens)
        
        # Calculate Entropy
        entropy = 0.0
        for freq in freq_dist.values():
            p = freq / token_count
            entropy -= p * math.log2(p)
            
        return {
            "token_count": token_count,
            "char_count": char_count,
            "word_count": word_count,
            "compression_ratio": round(compression_ratio, 4),
            "fragmentation_score": round(fragmentation_score, 4),
            "entropy": round(entropy, 4),
            "top_5_tokens": freq_dist.most_common(5)
        }
