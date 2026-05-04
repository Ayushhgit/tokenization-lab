from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List

from utils.setup_tokenizers import get_tokenizers
from analysis.metrics import TokenizerMetrics
from analysis.failure_detector import FailureDetector
from experiments.lab import ExperimentLab
from optimizer.prompt_optimizer import PromptOptimizer

app = FastAPI(title="Tokenization Intelligence System API")

tokenizers = get_tokenizers()
failure_detector = FailureDetector()
experiment_lab = ExperimentLab(tokenizers)

class TokenizeRequest(BaseModel):
    text: str
    tokenizer: str = "GPT-4o (tiktoken)"

@app.get("/tokenizers")
def list_tokenizers():
    return {"tokenizers": list(tokenizers.keys())}

@app.post("/tokenize")
def tokenize(req: TokenizeRequest):
    if req.tokenizer not in tokenizers:
        raise HTTPException(status_code=400, detail="Tokenizer not found")
        
    tok = tokenizers[req.tokenizer]
    result = tok.encode(req.text)
    metrics = TokenizerMetrics.calculate_metrics(req.text, result.tokens, result.token_ids)
    failures = failure_detector.detect(req.text, metrics, result.tokens)
    
    return {
        "text": req.text,
        "result": result.dict(),
        "metrics": metrics,
        "failures": failures
    }

@app.get("/experiments")
def run_experiments():
    results = experiment_lab.run_experiments()
    return {"experiments": results}

class OptimizeRequest(BaseModel):
    text: str
    tokenizer: str = "GPT-4o (tiktoken)"

@app.post("/optimize")
def optimize_prompt(req: OptimizeRequest):
    if req.tokenizer not in tokenizers:
        raise HTTPException(status_code=400, detail="Tokenizer not found")
        
    tok = tokenizers[req.tokenizer]
    optimizer = PromptOptimizer(tokenizer=tok)
    res = optimizer.optimize(req.text)
    return res
