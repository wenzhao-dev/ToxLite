# Tox-LiteMAS: Decoupled Dual-Knowledge & Generation-Free Multi-Agent Framework for Multi-Organ Toxicity Prediction and Global Industrial Chemical Screening

**Tox-LiteMAS** is a lightweight, mechanistically auditable multi-agent framework for zero-shot multi-organ toxicity prediction and planetary-scale industrial chemical hazard screening. It strictly decouples a **deterministic Execution Plane** (offline-frozen dual knowledge bases, training-free physicochemical/ADME/target priors, and leak-free entity-level QSDR probes) from a **generation-free Control Plane** (symmetric single-token Judgment-Evaluation Value [JEV] log-probability scoring, `J_route` conflict arbitration, and Mondrian class-conditional conformal risk triage).

## Repository Structure

```text
ToxLiteMAS/
├── README.md                          # Project  package specification
├── requirements.txt                   # Core and 
├── src/toxlitemas/                    # Core Tox-LiteMAS implementation
│   ├── __init__.py
│   ├── tox_litemas_engine.py          # J_route / J_screen / J_predict orchestrator & Critic repair
│   ├── chem_adme_module.py            # Module 1: Neutral physchem percentiles & ADME SMARTS
│   ├── bio_aop_module.py              # Module 2: HGNC normalization & Library B AOP traversal
│   ├── read_across_module.py          # Module 3: Leakage-isolated dual-polarity read-across
│   ├── step1_training_free_module.py  # Safe-drug physchem reference & OECD/OASIS reactivity
│   ├── step2_training_free_v4.py      # ChEMBL37 ONNX, ADMET-AI, FallbackGenRA & v4 context builder
│   ├── entity_qsdr_mapper.py          # M1: Leak-free EDKG & Tox21 entity-level QSDR probe suite
│   ├── structure_mie_tool.py          # Structure-to-MIE helper utilities
│   ├── qsar_generalization_module.py  # Cross-dataset QSAR generalization baseline module
│   ├── jev_symmetric.py               # Local PyTorch/Transformers Symmetric JEV & 3 leakage probes
│   ├── api_jev_judge.py               # OpenAI-compatible API Symmetric JEV judge (stdlib urllib)
│   ├── ood_split.py                   # MIE-signature OOD split & multi-label metric utilities
│   └── eval_rigor.py                  # Rigorous statistical evaluation helpers
├── data/
│   ├── dual_polarity_anchor/          # Frozen Library A (dual_polarity_anchor_db.json)
│   └── unified_aop_bio/               # Frozen Library B (unified_aop_bio_db.json)
```

---

## Installation

```bash
# 1. Create a Python 3.10+ environment
conda create -n toxlitemas python=3.10 -y
conda activate toxlitemas

# 2. Install core dependencies and the package in editable mode
pip install -r requirements.txt
pip install -e .

```

---

## Quickstart

### 1. API-Based Zero-Generation Symmetric JEV Inference

```bash
export LLM_BASE_URL="https://api.openai.com/v1"   # or any OpenAI-compatible logprobs endpoint
export LLM_API_KEY="your-api-key"
export LLM_MODEL="deepseek-v4.1-flash"

python -c "
from toxlitemas.api_jev_judge import APISymmetricJEVJudge
from toxlitemas.chem_adme_module import build_chem_adme_profile, format_chem_adme_text

judge = APISymmetricJEVJudge()
ctx = format_chem_adme_text(build_chem_adme_profile('O=C1NCCN1CCN1CC=C(c2cn(-c3ccc(F)cc3)c3ccc(Cl)cc23)CC1'))
print(judge.predict_organ_symmetric(ctx, 'Cardiotoxicity (hERG / Arrhythmia)'))
"