### Full Detailed Updated End-to-End Plan for Training the Two Models

This granular plan provides a step-by-step guide to train the two custom weak supervision models for Phase 2 of your pipeline, updated to incorporate 2025 state-of-the-art (SOTA) methods and best practices from biomedical NLP. The models are:

- **Model 1: PICO + Polarity + Certainty (Joint Conceptual Model)**: A multi-task NER model extracting Population, Intervention, Comparator, Outcome entities while jointly predicting polarity (e.g., positive/negative) and certainty (e.g., hedges like "may") as attributes. This leverages SOTA joint entity-attribute extraction via multi-task learning and instruction tuning, transforming NER into a generation-like task for better handling of dependencies (e.g., negated outcomes in RCTs).

- **Model 2: Stats + Context (Joint Evidence Model)**: A multi-task NER model extracting statistical entities (e.g., p-values, sample sizes, confidence intervals, effect sizes) and contextual modifiers (e.g., dosages, timeframes, settings), with built-in normalization. This uses parallel processing and synthetic pre-training for efficiency on numerical/qualifier patterns.

Key 2025 SOTA integrations:
- **Base architectures**: BioClinical ModernBERT (SOTA encoder for medical NER, outperforming prior models on classification/NER) or OpenMed NER variants (domain-adapted transformers with DAPT and LoRA for efficiency and adaptability).
- **Weak supervision advances**: LLM-augmented weak supervision (e.g., fine-tuning BioGPT-large or Med-PaLM variants for knowledge-free labeling), combining expert labels with weak sources, and hybrid frameworks (weak sup + DL) for restricted data.
- **Best practices**: Multi-task learning on multiple datasets (e.g., leveraging EBM-NLP for joint tasks), synthetic + real data balancing for robustness, instruction tuning (reframe NER as generation), zero/few-shot elements for low-data entities, parallel architectures (e.g., Bean-like for BioNER), debiasing via subgroup monitoring, and unsupervised elements for unlabeled data.
- **General principles**: Determinism (fixed seed=42, no runtime stochasticity), bias mitigation (diverse LFs, audits), efficiency (LoRA for fine-tuning, lightweight cross-encoders like OpenBioNER for zero-shot), and evaluation targeting F1 >0.85 with Cohen's Kappa >0.8 for attributes.

The plan is offline, reproducible, and assumes 4-8 weeks with 1-2 developers, a GPU machine (e.g., NVIDIA A100), and Python 3.12+ with libraries (transformers, spaCy, scispaCy, Snorkel, datasets, optuna). Track in Git with branches per model. Develop in parallel where possible.

#### Phase A: Setup and Environment Preparation (2-3 days)
1. Create a dedicated virtual environment: Install Python 3.12.3; pip install core libraries (transformers==4.45+, spaCy==3.8+, scispaCy==0.6+, snorkel==0.10+, datasets==2.20+, optuna==3.6+, torch==2.3+, rdkit for biomed utils if needed). Avoid internet-dependent installs post-setup.
2. Download SOTA base models: From Hugging Face, fetch BioClinical ModernBERT (SOTA 2025 encoder) or OpenMed NER (domain-adapted suite); for LLMs in weak sup, download BioGPT-large or Med-PaLM-2 variants (fine-tuned for biomed).
3. Set up project structure: Folders for data (raw/processed/gold), LFs (per model), models (checkpoints), scripts (acquisition/preprocess/lf_dev/agg/train/eval/deploy), logs, and notebooks (prototyping).
4. Define schemas in config.yaml: For Model 1: Entities as multi-task labels (e.g., "B-Outcome-positive-high_certainty" for joint); for Model 2: Stats with normalized formats (e.g., {"type": "P_VALUE", "value": float, "qualifier": str}). Include SOTA instruction prompts (e.g., "Generate PICO entities with polarity: [text]").
5. Enforce reproducibility: In all scripts, set seeds (random.seed(42), np.random.seed(42), torch.manual_seed(42)). Use deterministic algorithms in torch (e.g., torch.backends.cudnn.deterministic=True).
6. Prepare bias mitigation framework: Define subgroups (e.g., abstract length, domain, demographic in Population) for later audits.

#### Phase B: Data Acquisition and Preprocessing (4-6 days)
1. Acquire unlabeled RCT abstracts: Use BioPython to query PubMed for 15,000+ abstracts ("randomized controlled trial[pt]" AND 2015:2025[dp]); save as CSV (PMID, title, abstract). Diversify across domains (e.g., 30% cardiology, 30% oncology).
2. Integrate existing datasets: Download EBM-NLP (5,000+ PICO-annotated abstracts for Model 1), EvidenceOutcomes/CARE (700+ with stats/relations for Model 2). Use as weak label sources or gold subsets.
3. Curate gold-standard subsets: Manually annotate 300 abstracts per model (use LabelStudio/Prodigy; recruit 2-3 biomed experts). For Model 1: Label PICO spans + attributes (e.g., polarity via negation scope). For Model 2: Label stats/context with normalization. Compute inter-annotator agreement (Cohen's Kappa >0.8; resolve via discussion).
4. Generate synthetic data (2025 best practice): Use BioGPT-large to augment 5,000 samples—prompt: "Generate RCT abstract with [entities] like [examples]". Balance real:synthetic 70:30 for robustness.
5. Preprocess data: Normalize text (lowercase, punctuation removal via regex, abbreviation expansion with scispaCy). Tokenize sentences (spaCy en_core_sci_lg). Filter invalid (<50 words or no METHODS/RESULTS). Split: 80% dev (weak labeling), 10% val, 10% test (stratified by domain/year).
6. Apply data balancing: Oversample rare entities (e.g., Comparator via SMOTE-like for text); ensure demographic diversity in Population for bias mitigation.

#### Phase C: Labeling Function (LF) Development (6-8 days)
1. Brainstorm 20-25 LFs per model: Mix high-precision (ontologies), high-recall (heuristics), and LLM-augmented (knowledge-free weak sup).
2. Develop ontology LFs: For Model 1: UMLS/HPO/SNOMED matches via scispaCy (threshold=0.90); for polarity/certainty: Negex/Certainty lexicons. For Model 2: MeSH for contexts, custom dicts for stats.
3. Create heuristic LFs: For Model 1: Regex for PICO patterns (e.g., r'\d+ patients' for Population); rules for polarity (e.g., "not" within 3 tokens). For Model 2: Regex for stats (e.g., r'p\s?(<|>|<=|>=|=)?\s?0?\.\d+'); proximity for contexts (e.g., "mg/kg" near Intervention).
4. Build LLM-guided LFs (2025 advance): Use BioGPT-large with instruction-tuned prompts (e.g., for Model 1: "Extract PICO with polarity/certainty: [3-5 shots]. Text: [sentence]"). Run offline on batches; normalize in-LF (word2number for stats in Model 2).
5. Incorporate zero-shot elements (SOTA): Use OpenBioNER-like cross-encoder for description-based LFs (e.g., "Identify Outcome as clinical endpoint").
6. Test LFs: On 200-sample dev subset, compute coverage, precision/recall vs. gold. Refine for variations (e.g., add multilingual if needed, per 2025 weak sup advances).
7. Ensure diversity/debiasing: Include abstaining/negative LFs; cover lexical/phrasing variations; audit for subgroup biases (e.g., underrepresented populations).

#### Phase D: Weak Label Generation and Aggregation (4-5 days)
1. Apply LFs entity-at-a-time: For Model 1: Separate passes for PICO then attributes. For Model 2: Stats first, then context attachment. Output IOB matrix per abstract.
2. Aggregate with probabilistic model (Snorkel 2025 updates): Fit LabelModel on matrix (seed=42); use weighted votes (ontologies 2x, LLMs 1.5x). Incorporate hybrid weak sup (expert labels from datasets as high-weight LFs).
3. Handle noise/attributes: For Model 1: Joint labels via multi-task aggregation (e.g., propagate polarity to Outcome). For Model 2: Post-agg normalization (e.g., quantities library for units).
4. Generate dataset: Save as Hugging Face format with soft/hard weak labels. Filter low-confidence (<65% agreement); add synthetic data.
5. Quality audit: Manual review 100 samples; log stats (e.g., label noise estimate).

#### Phase E: End Model Training and Fine-Tuning (7-10 days)
1. Select architecture: Base on BioClinical ModernBERT with LoRA (efficient adaptation, 2025 SOTA). For joint: Multi-task heads (shared encoder, separate for entities/attributes); use parallel branches like Bean for speed.
2. Instruction tuning (2025 best practice): Reframe as generation (e.g., input: "Extract PICO with polarity/certainty from: [text]"; output: structured spans).
3. Training setup: Transformers Trainer; weak-labeled dev as input. Params: epochs=4-6, batch=32, lr=2e-5 (AdamW optimizer), seed=42. Multi-task loss: Weighted cross-entropy (attributes 0.3x emphasis).
4. Incorporate advances: Pre-train on synthetic biomed data (GLiNER-BioMed style); use adversarial training for debiasing.
5. Run on GPU: Monitor with TensorBoard; early stop on val F1. For Model 1: Focus on attribute accuracy; for Model 2: Add custom normalization loss.
6. Efficiency tweaks: LoRA rank=16; quantize to 8-bit if needed.

#### Phase F: Evaluation, Iteration, and Optimization (5-7 days)
1. Core metrics: On gold test: Per-entity F1/precision/recall; joint metrics (e.g., exact match for PICO+attributes). Target F1 >0.85 overall, >0.80 for attributes.
2. SOTA benchmarks: Compare to OpenMed/OpenBioNER baselines; test on EBM-NLP/SciERC for joint extraction.
3. Error analysis: Categorize (e.g., long entities via LLMs); iterate LFs/training 3x.
4. Bias/debias audit: Subgroup performance (e.g., demographic F1); apply reweighting if skewed.
5. Hyperparameter tuning: Optuna (30 trials, seed=42) for lr, LoRA rank, loss weights.
6. Determinism test: Run twice; assert identical checkpoints/outputs.

#### Phase G: Deployment and Documentation (3-4 days)
1. Export: Save as spaCy pipelines (for Phase 2 integration) or transformers models; include inference scripts (batch_size=64).
2. Integrate: Update `2_extract_data.py` with model loads (e.g., nlp1 = pipeline('ner', model='pico_model')).
3. Document: README with SOTA rationale, LF lists, metrics, repro steps. Version v1.0.
4. Maintenance: Quarterly retrain protocol with new 2025+ abstracts; monitor for AI-generated content biases.