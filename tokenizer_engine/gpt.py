import tiktoken
from typing import List
from .base import BaseTokenizer, TokenizationResult

class GPTTokenizer(BaseTokenizer):
    def __init__(self, model_name: str = "gpt-4o"):
        self.model_name = model_name
        self.encoding = tiktoken.encoding_for_model(model_name)

    def encode(self, text: str) -> TokenizationResult:
        token_ids = self.encoding.encode(text)
        # To get the string representation of each token
        tokens = [self.encoding.decode([tid]) for tid in token_ids]
        
        return TokenizationResult(
            tokens=tokens,
            token_ids=token_ids,
            token_count=len(token_ids)
        )

    def decode(self, token_ids: List[int]) -> str:
        return self.encoding.decode(token_ids)
