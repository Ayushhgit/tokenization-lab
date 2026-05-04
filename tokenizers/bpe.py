import collections
import re
from typing import List, Dict, Tuple
from .base import BaseTokenizer, TokenizationResult

class CustomBPETokenizer(BaseTokenizer):
    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.merges: Dict[Tuple[str, str], str] = {}
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.split_pattern = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def _get_stats(self, splits: List[List[str]]) -> collections.Counter:
        counts = collections.Counter()
        for word in splits:
            for pair in zip(word, word[1:]):
                counts[pair] += 1
        return counts

    def _merge(self, splits: List[List[str]], pair: Tuple[str, str]) -> List[List[str]]:
        new_splits = []
        for word in splits:
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == pair[0] and word[i+1] == pair[1]:
                    new_word.append(pair[0] + pair[1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            new_splits.append(new_word)
        return new_splits

    def train(self, text: str):
        import regex as re_local
        # Initial split using a simple regex (or just use characters for simplicity, but word boundaries help)
        # Using a basic word-boundary pre-tokenization
        words = re_local.findall(r"""'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""", text)
        
        # Split into characters
        splits = [[c for c in word] for word in words]
        
        # Initial vocabulary (characters)
        unique_chars = set(text)
        self.vocab = {c: i for i, c in enumerate(sorted(list(unique_chars)))}
        
        num_merges = self.vocab_size - len(self.vocab)
        if num_merges <= 0:
            return
            
        for i in range(num_merges):
            stats = self._get_stats(splits)
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            splits = self._merge(splits, best_pair)
            self.merges[best_pair] = best_pair[0] + best_pair[1]
            new_token = best_pair[0] + best_pair[1]
            self.vocab[new_token] = len(self.vocab)
            
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str) -> TokenizationResult:
        if not self.vocab:
            # Fallback if not trained
            self.train(text)
            
        import regex as re_local
        words = re_local.findall(r"""'(?:[sdmt]|ll|ve|re)| ?\w+| ?[^\s\w]+|\s+(?!\S)|\s+""", text)
        tokens = []
        
        for word in words:
            word_chars = [c for c in word]
            while len(word_chars) > 1:
                stats = collections.Counter(zip(word_chars, word_chars[1:]))
                # Find the earliest pair that was merged
                pair_to_merge = None
                earliest_merge = float('inf')
                for pair in stats:
                    if pair in self.merges:
                        # Find when it was merged by checking vocab id (lower is earlier)
                        merged_token = self.merges[pair]
                        if self.vocab[merged_token] < earliest_merge:
                            earliest_merge = self.vocab[merged_token]
                            pair_to_merge = pair
                
                if not pair_to_merge:
                    break
                    
                # Apply merge
                new_word = []
                i = 0
                while i < len(word_chars):
                    if i < len(word_chars) - 1 and word_chars[i] == pair_to_merge[0] and word_chars[i+1] == pair_to_merge[1]:
                        new_word.append(pair_to_merge[0] + pair_to_merge[1])
                        i += 2
                    else:
                        new_word.append(word_chars[i])
                        i += 1
                word_chars = new_word
            tokens.extend(word_chars)
            
        token_ids = [self.vocab.get(t, -1) for t in tokens] # -1 for UNK
        return TokenizationResult(tokens=tokens, token_ids=token_ids, token_count=len(tokens))

    def decode(self, token_ids: List[int]) -> str:
        return "".join([self.inverse_vocab.get(tid, "") for tid in token_ids])
