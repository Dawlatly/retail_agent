# Retail Analytics Hybrid Agent (DSPy + LangGraph + Ollama + SQLite)

This is a production-grade, fully local Retail Analytics Copilot that:

- Uses **RAG** over local docs
- Uses **SQL** over SQLite Northwind
- Uses **LangGraph** for orchestration
- Uses **DSPy** to optimize **NL→SQL generation**
- Uses **Phi-3.5-mini-instruct (Ollama)** as the local LLM

## Key Components

- **Hybrid agent** with ≥6 nodes
- **Repair loop** for SQL + output format validation
- **DSPy training** for NL→SQL with before/after metrics
- **Strict output contract** matching the assessment
- **Citations** for both docs + DB tables
- **No external network calls at inference**

## How to Run

```
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M

python run_agent_hybrid.py --batch sample_questions_hybrid_eval.jsonl --out outputs_hybrid.jsonl
```
