# Topic Modelling of Customer Reviews with NLP (Methods Overview)

An overview of the natural language processing pipeline I built to find the main themes in negative customer reviews, comparing classical, transformer-based and large language model (LLM) approaches to topic modelling.

**Tools:** Python, pandas, NLTK, WordCloud, BERTopic, UMAP, Hugging Face Transformers, Ollama (Phi-4-mini), Gensim, pyLDAvis, scikit-learn, Matplotlib, seaborn, Jupyter

> **About this repository:** this project used confidential client data, so the code, data, findings and client details are not shared here. This page describes only the techniques I used and why.

## Goal

Customer reviews are a large, unstructured source of feedback. The aim was to turn thousands of free-text reviews into a short list of clear, evidence-backed themes behind negative feedback, and to check those themes using several independent methods.

## Pipeline

| Step | Technique | Why |
|---|---|---|
| 1. Data preparation | Cleaned and merged reviews from two online review platforms, handled missing text, and filtered negative reviews by star rating | Focuses the analysis on dissatisfied customers, using a consistent definition across both sources |
| 2. Exploratory text analysis | Tokenisation, stop-word removal, word-frequency plots and word clouds, comparing all reviews against negative reviews | A quick baseline view of complaint language before modelling |
| 3. Transformer topic modelling | **BERTopic** with UMAP dimensionality reduction, inspected through interactive cluster maps, top-word bar charts and a topic similarity heatmap | Groups reviews by meaning rather than by shared words, so similar complaints phrased differently end up together |
| 4. Focused re-analysis | Re-ran topic modelling on the subset of sources with the most negative feedback | Tests whether the general themes hold where the problems are concentrated |
| 5. Emotion analysis | Pre-trained BERT emotion classifier (`bert-base-uncased-emotion`), then BERTopic on the reviews classified as angry | Separates the most strongly felt complaints from mild dissatisfaction |
| 6. LLM-assisted topic extraction | **Phi-4-mini** run locally with Ollama, prompted to return structured topics for each review, then clustered with BERTopic | Uses an LLM's reading of each review, then condenses the output into themes |
| 7. Classical cross-check | **Gensim LDA** with pyLDAvis visualisation | An independent, probabilistic method to check that the themes are not an artefact of one technique |

## Approach to reliable results

- **Triangulation:** compared themes across word frequency, three BERTopic runs, an LLM and LDA. Only themes that appeared consistently were treated as robust.
- **Reproducibility:** fixed random seeds for UMAP and LDA, so topic results can be repeated.
- **Running models locally:** the LLM ran on the machine through Ollama, so no review text was sent to an external API.
- **Interpretability:** each topic was checked against representative reviews and top words, not just its automatic label.

## What I learned

- Classical methods such as word counts and LDA are fast and transparent, but struggle with short texts and varied phrasing. Transformer embeddings capture meaning much better.
- Combining emotion classification with topic modelling sharpens the focus on the issues that matter most to customers.
- LLMs can extract useful structured topics from free text, but the output needs consistent prompting and an aggregation step to turn it into reliable themes.
- Clear communication matters: the end product was a stakeholder report with specific, evidence-backed recommendations.

## About

Completed by **Sylvia Poon** as the topic project for Course 3 (Weeks 4 and 5) of the University of Cambridge Data Science Career Accelerator, using real client data.
