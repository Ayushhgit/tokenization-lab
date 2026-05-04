from typing import Dict, Any, List

class FailureDetector:
    def __init__(self, frag_threshold: float = 2.5, compression_threshold: float = 0.8):
        self.frag_threshold = frag_threshold
        self.compression_threshold = compression_threshold

    def detect(self, text: str, metrics: Dict[str, Any], tokens: List[str]) -> List[Dict[str, Any]]:
        failures = []
        
        # 1. Over-fragmentation
        if metrics["fragmentation_score"] > self.frag_threshold:
            failures.append({
                "type": "Over-fragmentation",
                "severity": "High",
                "reason": f"Average tokens per word is {metrics['fragmentation_score']}, exceeding threshold of {self.frag_threshold}.",
                "suggestion": "Tokenizer may lack vocabulary for the domain (e.g., emojis, code, non-English)."
            })
            
        # 2. Token Explosion
        if metrics["compression_ratio"] > self.compression_threshold:
            failures.append({
                "type": "Token Explosion",
                "severity": "Critical",
                "reason": f"Compression ratio is {metrics['compression_ratio']} (tokens/char), near character-level tokenization.",
                "suggestion": "Inputs are likely unseen or highly repetitive garbage characters."
            })
            
        # 3. Inefficient Splits (detect single char tokens that are common)
        single_char_tokens = [t for t in tokens if len(t.replace('##', '').strip()) == 1 and t.isalnum()]
        if len(single_char_tokens) / max(metrics["token_count"], 1) > 0.4:
            failures.append({
                "type": "Inefficient Splits",
                "severity": "Medium",
                "reason": ">40% of tokens are single characters.",
                "suggestion": "Check vocabulary or BPE merge rules. Normal words are being split heavily."
            })
            
        return failures
