from pydantic import BaseModel
from typing import List
from abc import ABC, abstractmethod

class TokenizationResult(BaseModel):
    tokens: List[str]
    token_ids: List[int]
    token_count: int

class BaseTokenizer(ABC):
    @abstractmethod
    def encode(self, text: str) -> TokenizationResult:
        pass
    
    @abstractmethod
    def decode(self, token_ids: List[int]) -> str:
        pass
