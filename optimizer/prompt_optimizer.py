from sentence_transformers import SentenceTransformer, util
import regex as re
from typing import Dict, Any, List
from tokenizer_engine.base import BaseTokenizer

class PromptOptimizer:
    def __init__(self, tokenizer: BaseTokenizer, similarity_threshold: float = 0.85):
        self.tokenizer = tokenizer
        self.similarity_threshold = similarity_threshold
        # Load a small, fast sentence transformer model
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
    def _generate_candidates(self, prompt: str) -> List[str]:
        candidates = [prompt]
        
        # Rule 1: Remove multiple spaces
        c1 = re.sub(r'\s+', ' ', prompt)
        if c1 not in candidates: candidates.append(c1)
        
        # Rule 2: Remove filler words (very basic)
        fillers = [" please", " basically", " essentially", " just", " very", " really", " actually"]
        c2 = prompt
        for f in fillers:
            c2 = c2.replace(f, "")
        if c2 not in candidates: candidates.append(c2)
            
        # Rule 3: Remove unnecessary punctuation
        c3 = re.sub(r'([.,!?])\1+', r'\1', prompt)
        if c3 not in candidates: candidates.append(c3)
            
        return candidates

    def optimize(self, prompt: str) -> Dict[str, Any]:
        candidates = self._generate_candidates(prompt)
        
        # Original metrics
        orig_enc = self.tokenizer.encode(prompt)
        orig_tokens = orig_enc.token_count
        
        best_candidate = prompt
        min_tokens = orig_tokens
        best_sim = 1.0
        
        if len(candidates) > 1:
            # Calculate embeddings
            embeddings = self.model.encode(candidates)
            orig_emb = embeddings[0]
            
            for i, cand in enumerate(candidates[1:], 1):
                sim = util.cos_sim(orig_emb, embeddings[i]).item()
                if sim >= self.similarity_threshold:
                    cand_enc = self.tokenizer.encode(cand)
                    if cand_enc.token_count < min_tokens:
                        min_tokens = cand_enc.token_count
                        best_candidate = cand
                        best_sim = sim
                        
        token_savings = orig_tokens - min_tokens
        savings_percent = (token_savings / orig_tokens * 100) if orig_tokens > 0 else 0
        
        return {
            "original_prompt": prompt,
            "optimized_prompt": best_candidate,
            "original_tokens": orig_tokens,
            "optimized_tokens": min_tokens,
            "similarity_score": round(best_sim, 4),
            "token_savings": token_savings,
            "savings_percent": round(savings_percent, 2)
        }
