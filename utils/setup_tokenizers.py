from tokenizer_engine.bpe import CustomBPETokenizer
from tokenizer_engine.wordpiece import SimplifiedWordPieceTokenizer
from tokenizer_engine.gpt import GPTTokenizer

def get_tokenizers():
    # 1. GPT Tokenizer
    gpt = GPTTokenizer()
    
    # 2. Custom BPE
    bpe = CustomBPETokenizer(vocab_size=500)
    # Train it on a small corpus
    corpus = "Machine learning is a field of inquiry devoted to understanding and building methods that learn. The quick brown fox jumps over the lazy dog. Bhai kal movie dekhne chalega. Hello world."
    bpe.train(corpus)
    
    # 3. WordPiece
    # Simple vocab
    vocab = {
        "[UNK]": 0, "the": 1, "quick": 2, "brown": 3, "fox": 4, "jump": 5, "##s": 6, 
        "over": 7, "lazy": 8, "dog": 9, ".": 10, "Hello": 11, "world": 12, "Machine": 13,
        "learn": 14, "##ing": 15, "is": 16, "a": 17, "field": 18, "of": 19, "inquiry": 20
    }
    # Add alphabet characters as fallback
    import string
    for i, char in enumerate(string.ascii_letters + string.digits):
        if char not in vocab:
            vocab[char] = len(vocab)
            vocab["##"+char] = len(vocab)
            
    wp = SimplifiedWordPieceTokenizer(vocab=vocab)
    
    return {
        "GPT-4o (tiktoken)": gpt,
        "Custom BPE": bpe,
        "Simplified WordPiece": wp
    }
