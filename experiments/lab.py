import pandas as pd
from typing import Dict, List, Any
from tokenizer_engine.base import BaseTokenizer
from analysis.metrics import TokenizerMetrics
from analysis.failure_detector import FailureDetector

class ExperimentLab:
    def __init__(self, tokenizers: Dict[str, BaseTokenizer]):
        self.tokenizers = tokenizers
        self.failure_detector = FailureDetector()
        
    def get_test_datasets(self) -> Dict[str, str]:
        return {
            "English": "The quick brown fox jumps over the lazy dog. It is a very common sentence.",
            "Hinglish": "Bhai, kal movie dekhne chalega? It's going to be very exciting, samajh gaya na?",
            "Code_Python": "def calculate_sum(a, b):\n    '''Returns sum of a and b'''\n    return a + b",
            "Emoji_Heavy": "Hello 👋 World! 🌍 How are you doing today? 🤔🔥🚀",
            "Long_Form": "Machine learning is a field of inquiry devoted to understanding and building methods that 'learn', that is, methods that leverage data to improve performance on some set of tasks. It is seen as a part of artificial intelligence.",
            "Short_Form": "Yes."
        }

    def run_experiments(self) -> List[Dict[str, Any]]:
        datasets = self.get_test_datasets()
        results = []
        
        for name, text in datasets.items():
            for tok_name, tokenizer in self.tokenizers.items():
                result = tokenizer.encode(text)
                metrics = TokenizerMetrics.calculate_metrics(text, result.tokens, result.token_ids)
                failures = self.failure_detector.detect(text, metrics, result.tokens)
                
                results.append({
                    "Dataset": name,
                    "Tokenizer": tok_name,
                    "Text": text,
                    "Token_Count": metrics["token_count"],
                    "Compression_Ratio": metrics["compression_ratio"],
                    "Fragmentation": metrics["fragmentation_score"],
                    "Entropy": metrics["entropy"],
                    "Failures": len(failures),
                    "Failure_Details": failures
                })
        return results

    def get_results_df(self) -> pd.DataFrame:
        results = self.run_experiments()
        # Exclude detailed structures for clean dataframe display
        df_data = []
        for r in results:
            df_data.append({
                "Dataset": r["Dataset"],
                "Tokenizer": r["Tokenizer"],
                "Token_Count": r["Token_Count"],
                "Comp_Ratio": r["Compression_Ratio"],
                "Frag_Score": r["Fragmentation"],
                "Entropy": r["Entropy"],
                "Failures": r["Failures"]
            })
        return pd.DataFrame(df_data)
