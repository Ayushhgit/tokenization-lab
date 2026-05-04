import streamlit as st
import pandas as pd
import sys
import os

# Ensure the root directory is in sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.setup_tokenizers import get_tokenizers
from analysis.metrics import TokenizerMetrics
from analysis.failure_detector import FailureDetector
from experiments.lab import ExperimentLab
from optimizer.prompt_optimizer import PromptOptimizer

st.set_page_config(page_title="Tokenization Intelligence System", layout="wide")

@st.cache_resource
def load_tokenizers():
    return get_tokenizers()

tokenizers = load_tokenizers()
failure_detector = FailureDetector()

st.title("🧠 Tokenization Intelligence System (TIS)")
st.markdown("Deeply analyze, compare, and optimize tokenization behavior across multiple tokenizers.")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Tokenizer Analysis", "⚖️ Comparison", "🧪 Experiments", "✨ Prompt Optimizer"])

with tab1:
    st.header("Single Tokenizer Analysis")
    col1, col2 = st.columns([1, 2])
    
    with col1:
        selected_tok = st.selectbox("Select Tokenizer", list(tokenizers.keys()))
        input_text = st.text_area("Input Text", "The quick brown fox jumps over the lazy dog. 🚀🔥", height=150)
        
        # Cost Estimator (OpenAI GPT-4o context)
        price_per_1M_input = 5.0 # $5 per 1M tokens for gpt-4o input
        
    tokenizer = tokenizers[selected_tok]
    
    if input_text:
        result = tokenizer.encode(input_text)
        metrics = TokenizerMetrics.calculate_metrics(input_text, result.tokens, result.token_ids)
        failures = failure_detector.detect(input_text, metrics, result.tokens)
        
        with col2:
            st.subheader("Metrics")
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Token Count", metrics["token_count"])
            m_col2.metric("Compression Ratio", metrics["compression_ratio"])
            m_col3.metric("Fragmentation Score", metrics["fragmentation_score"])
            m_col4.metric("Entropy", metrics["entropy"])
            
            cost = (metrics["token_count"] / 1_000_000) * price_per_1M_input
            st.info(f"💸 Estimated Cost (GPT-4o Input Pricing): **${cost:.6f}**")
            
            if failures:
                st.subheader("⚠️ Tokenization Issues Detected")
                for f in failures:
                    st.error(f"**{f['type']}** ({f['severity']}): {f['reason']} -> {f['suggestion']}")
            
            st.subheader("Token Breakdown")
            # Color-coded display
            colors = ["#FFB6C1", "#ADD8E6", "#90EE90", "#FFDAB9", "#E6E6FA"]
            html = ""
            for i, token in enumerate(result.tokens):
                color = colors[i % len(colors)]
                # Escape html chars
                safe_tok = token.replace('<', '&lt;').replace('>', '&gt;')
                html += f'<span style="background-color: {color}; color: black; padding: 2px 4px; margin: 2px; border-radius: 3px; display: inline-block;">{safe_tok}</span>'
            st.markdown(html, unsafe_allow_html=True)
            
            st.subheader("Top Tokens")
            df_top = pd.DataFrame(metrics["top_5_tokens"], columns=["Token", "Frequency"])
            st.bar_chart(df_top.set_index("Token"))

with tab2:
    st.header("Side-by-Side Comparison")
    comp_text = st.text_area("Text to Compare", "Defend the objective at all costs! 🛡️ Let's write some code: def main(): pass", height=100)
    
    if comp_text:
        cols = st.columns(len(tokenizers))
        for i, (name, tok) in enumerate(tokenizers.items()):
            with cols[i]:
                st.subheader(name)
                res = tok.encode(comp_text)
                met = TokenizerMetrics.calculate_metrics(comp_text, res.tokens, res.token_ids)
                st.metric("Tokens", met["token_count"])
                st.write(f"**Compression:** {met['compression_ratio']}")
                st.write(f"**Fragmentation:** {met['fragmentation_score']}")

with tab3:
    st.header("Experimentation Lab")
    st.write("Run predefined datasets across all tokenizers to measure efficiency.")
    
    if st.button("Run Experiments"):
        with st.spinner("Running..."):
            lab = ExperimentLab(tokenizers)
            df = lab.get_results_df()
            st.dataframe(df, use_container_width=True)
            
            st.subheader("Token Count by Dataset & Tokenizer")
            pivot_df = df.pivot(index="Dataset", columns="Tokenizer", values="Token_Count")
            st.bar_chart(pivot_df)

with tab4:
    st.header("Prompt Optimization Engine")
    st.write("Reduce token count while preserving semantic meaning.")
    
    opt_text = st.text_area("Prompt to Optimize", "Can you please basically explain to me how machine learning actually works?", height=100)
    opt_tok_name = st.selectbox("Optimizer Tokenizer", list(tokenizers.keys()), index=0)
    
    if st.button("Optimize Prompt"):
        with st.spinner("Optimizing..."):
            optimizer = PromptOptimizer(tokenizer=tokenizers[opt_tok_name])
            res = optimizer.optimize(opt_text)
            
            st.success("Optimization Complete!")
            o_col1, o_col2, o_col3 = st.columns(3)
            o_col1.metric("Original Tokens", res["original_tokens"])
            o_col2.metric("Optimized Tokens", res["optimized_tokens"], delta=f"-{res['token_savings']} tokens")
            o_col3.metric("Similarity Score", res["similarity_score"])
            
            st.text_area("Optimized Prompt", res["optimized_prompt"], height=100)
