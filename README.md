# Toxicity Detection and Mitigation Pipeline

A transformer-based NLP system that detects, removes, and evaluates toxic content at the sentence level.

## Overview

This project implements a 3-stage pipeline:

1. **Detection**  
   Uses a fine-tuned BERT model (Toxic-BERT) to classify sentences as toxic or non-toxic.

2. **Mitigation**  
   Replaces toxic sentences with masked output while preserving safe content.

3. **Evaluation**  
   Measures effectiveness using:
   - Toxicity score (before vs after)
   - Semantic similarity (Sentence-BERT)

## Features

- Sentence-level toxicity detection
- Context-aware classification using transformers
- Rule-based handling of edge cases (figurative language, low-confidence outputs)
- Semantic similarity evaluation using embeddings
- Interactive UI built with Gradio

## Tech Stack

- Python
- Transformers (HuggingFace)
- PyTorch
- Sentence-Transformers
- Gradio

## How It Works

Input text is split into sentences → each sentence is classified → toxic sentences are removed → results are evaluated and displayed.

## Run Locally

```bash
python app.py


## Example

Input:
I love this app. You are an idiot. This is great.

Output:
I love this app. *************** This is great.

## Limitations

- Struggles with sarcasm and nuanced intent  
- Sentence-level processing (no conversation context) 
- Relies on dataset bias, which may affect generalization