# Tokenization Intelligence System (TIS)

TIS is a production-grade system designed to deeply analyze, compare, and optimize tokenization behavior across multiple tokenizers and input types. It provides insights into how text is converted to tokens by various algorithms, exposing inefficiencies and providing strategies for prompt token optimization.

## Architecture Diagram

```mermaid
graph TD;
    UI[Visualization Layer (Streamlit)] -->|Interacts with| API[API/Controller Layer]
    API -->|Uses| TE[Tokenization Engine]
    API -->|Uses| AE[Analysis Engine]
    API -->|Uses| OE[Optimization Engine]
    API -->|Uses| EL[Experimentation Lab]

    subgraph Tokenization Engine
        BPE[Custom Trainable BPE]
        WP[Simplified WordPiece]
        GPT[GPT-4o tiktoken]
    end

    subgraph Analysis Engine
        Metrics[Metrics Calculator]
        Failures[Tokenization Failure Detector]
    end

    subgraph Optimization Engine
        CandGen[Candidate Generator]
        SemSim[Semantic Similarity Evaluator]
    end
```

## System Modules

### 1. Tokenization Engine
Includes standard base interfaces and three implementations:
- **Custom BPE**: A trainable Byte-Pair Encoding tokenizer that builds vocab from a corpus.
- **Simplified WordPiece**: A greedy longest-match-first tokenizer that utilizes a predefined vocabulary and subword (`##`) splitting.
- **GPT Tokenizer**: A production-grade wrapper around OpenAI's `tiktoken`.

### 2. Analysis Engine & Metrics
The Analysis engine computes several advanced metrics:
- **Token Count**: Total number of tokens generated.
- **Compression Ratio**: `Tokens / Characters`. A lower ratio is generally better. If this ratio approaches 1.0, the tokenizer is essentially doing character-level tokenization.
- **Fragmentation Score**: `Tokens / Words`. Measures how many pieces a standard word is broken into. High values mean the vocabulary doesn't suit the domain.
- **Entropy**: Distribution of token frequencies. Lower entropy means fewer unique tokens dominate the sequence, indicating repetitive patterns or small effective vocabulary usage.

**Failure Detector:** Identifies Over-fragmentation (frag > 2.5), Token Explosion (compression > 0.8), and Inefficient Splits.

### 3. Experimentation Lab
Runs predefined datasets (English, Hinglish, Code, Emojis, Long/Short text) across all tokenizers.

### 4. Prompt Optimization Engine
Reduces token costs while maintaining semantic meaning. It uses rule-based heuristic generation paired with an embedding model (`sentence-transformers/all-MiniLM-L6-v2`) to ensure that the compressed prompt retains at least 85% cosine similarity with the original prompt.

## Insights Discovered

1. **Emojis & Non-English Scripts Explosion**: Standard tokenizers like WordPiece or older BPEs heavily fragment emojis and Hinglish words. GPT-4o's tiktoken handles emojis significantly better, often merging them efficiently, whereas custom or simplified vocabularies revert to character-level or `[UNK]` tokens, causing "Token Explosion".
2. **Code Tokenization vs. Text Tokenization**: Source code contains many special characters and indentations. Tokenizers that merge multiple spaces into single tokens (like GPT-4o) drastically reduce token counts for Python code compared to naive word-level tokenizers.
3. **The "Filler" Penalty**: Prompts filled with conversational filler ("please", "basically", "actually") can add 10-20% more tokens without adding semantic value. The Optimization Engine successfully identifies and removes these while retaining high embedding similarity, resulting in direct cost savings.
4. **Fragmentation Score as a Quality Metric**: When the fragmentation score exceeds 2.0-2.5, the LLM will likely perform worse and slower, as it has to reason across many sub-word fragments instead of cohesive semantic units.

## Installation & Running

This project uses `uv` for dependency management.

```bash
uv sync # Ensure dependencies are installed
uv run streamlit run ui/app.py
```

Alternatively, to run the FastAPI backend:
```bash
uv run uvicorn api.main:app --reload
```
