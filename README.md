# New Math Verifier

This is a new math verification system that focuses on evaluating the Chain of Thought (CoT) reasoning process rather than just the final answer. It implements the "absurdity" scoring algorithm you described in your documentation using a dual-channel architecture.

## Features

- **Dual-Channel Architecture**: Fast approximate scorer for real-time evaluation and fine structure analyzer for comprehensive analysis
- **Six-Dimensional Scoring**: Evaluates semantic content, structural integrity, step order, logical consistency, numerical vs symbolic errors, and final answer consistency
- **Math Expression Evaluation**: Uses SymPy for symbolic math comparison
- **Step Alignment**: Aligns predicted steps with reference steps using similarity metrics
- **Extensible**: Easy to add new evaluation metrics and approaches

## Components

- `cot_evaluator.py`: Core Chain of Thought evaluation logic
- `math_evaluator.py`: Mathematical expression and final answer evaluation
- `confidence_evaluator.py`: Model confidence integration framework
- `math_verifier.py`: Main verifier that combines all components

## Usage

```bash
pip install -r requirements.txt
python main.py --predicted-cot "Your predicted Chain of Thought" --reference-cot "Reference Chain of Thought"
```

## Example

The system is designed to give lower "wrongness" scores to reasoning that follows the correct logical path, even if the final answer is incorrect due to minor calculation errors. Conversely, it gives high "wrongness" scores to reasoning that follows an illogical path, even if the final answer happens to be correct by coincidence.

## Architecture

The system implements the dual-channel architecture as specified:
1. **Fast Approximate Scorer**: Uses quick similarity metrics and greedy alignment for real-time evaluation
2. **Fine Structure Analyzer**: Uses comprehensive analysis including step alignment, logical consistency checks, and detailed error classification