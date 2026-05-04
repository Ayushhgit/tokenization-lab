from typing import List, Dict
from .base import BaseTokenizer, TokenizationResult

class SimplifiedWordPieceTokenizer(BaseTokenizer):
    def __init__(self, vocab: Dict[str, int]):
        """
        vocab should be a dict of token string to id.
        e.g., {'the': 1, 'un': 2, '##known': 3, '[UNK]': 0}
        """
        self.vocab = vocab
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
        self.unk_token = "[UNK]"
        if self.unk_token not in self.vocab:
            self.vocab[self.unk_token] = 0
            self.inverse_vocab[0] = self.unk_token
            
    def _greedy_longest_match(self, word: str) -> List[str]:
        tokens = []
        start = 0
        while start < len(word):
            end = len(word)
            match = None
            while start < end:
                substr = word[start:end]
                if start > 0:
                    substr = "##" + substr
                if substr in self.vocab:
                    match = substr
                    break
                end -= 1
            if match is None:
                return [self.unk_token] # Unknown character -> fallback whole word to UNK
            tokens.append(match)
            start = end
        return tokens

    def encode(self, text: str) -> TokenizationResult:
        import regex as re
        # Basic word split
        words = re.findall(r"\w+|[^\w\s]", text)
        
        all_tokens = []
        for word in words:
            tokens = self._greedy_longest_match(word)
            all_tokens.extend(tokens)
            
        token_ids = [self.vocab.get(t, self.vocab[self.unk_token]) for t in all_tokens]
        return TokenizationResult(tokens=all_tokens, token_ids=token_ids, token_count=len(all_tokens))

    def decode(self, token_ids: List[int]) -> str:
        text = ""
        for tid in token_ids:
            token = self.inverse_vocab.get(tid, self.unk_token)
            if token.startswith("##"):
                text += token[2:]
            else:
                if text:
                    text += " " + token
                else:
                    text += token
        # Basic cleanup of punctuation spaces (simplified)
        import regex as re
        text = re.sub(r' ([^\w\s])', r'\1', text)
        return text
