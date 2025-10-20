"""
Chain of Thought (CoT) Evaluator for Mathematical Reasoning

This module implements the core functionality for evaluating the reasoning process
(step-by-step Chain of Thought) in mathematical problem solving, based on the
"absurdity" scoring algorithm described in your documentation.

The system implements a dual-channel architecture:
- Fast Approximate Scorer: For real-time evaluation during RL training
- Fine Structure Analyzer: For comprehensive offline analysis
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import re
import warnings
warnings.filterwarnings("ignore")
import os

# Try to import sentence transformers and other dependencies
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    EMBEDDING_AVAILABLE = True
except ImportError:
    EMBEDDING_AVAILABLE = False
    print("Warning: sentence-transformers or sklearn not available. Some features will be disabled.")

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    NLI_AVAILABLE = True
except ImportError:
    NLI_AVAILABLE = False
    print("Warning: transformers not available. Some features will be disabled.")

try:
    from bert_score import score as bert_score
    BERTSCORE_AVAILABLE = True
except ImportError:
    BERTSCORE_AVAILABLE = False
    print("Info: bert-score not available. Fast channel will fall back to embedding similarity.")


@dataclass
class StepAlignmentResult:
    """Result of step alignment between prediction and reference steps"""
    matched_pairs: List[Tuple[int, int]]  # (pred_idx, ref_idx)
    pred_unmatched: List[int]  # Unmatched prediction step indices
    ref_unmatched: List[int]  # Unmatched reference step indices
    alignment_score: float  # Overall alignment quality score


@dataclass
class CotEvaluationResult:
    """Complete result of CoT evaluation"""
    absurdity_score: float
    components: Dict[str, float]  # Individual component scores
    step_evaluations: List[Dict]  # Detailed evaluation per step
    alignment_result: Optional[StepAlignmentResult] = None
    primary_error_step: Optional[int] = None
    primary_error_reason: Optional[str] = None


class CotEvaluator:
    """Main evaluator for Chain of Thought reasoning processes"""
    
    def __init__(self, 
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 nli_model_name: Optional[str] = None):
        """
        Initialize the CoT evaluator
        
        Args:
            embedding_model_name: Name of sentence transformer model for embeddings
            nli_model_name: Name of NLI model for logical consistency checking
        """
        self.embedding_model_name = embedding_model_name
        if nli_model_name is None:
            local_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "models", "roberta-large-mnli")
            )
            self.nli_model_name = local_dir if os.path.isdir(local_dir) else "roberta-large-mnli"
        else:
            self.nli_model_name = nli_model_name
        
        # Initialize models if available
        self.embedding_model = None
        self.nli_model = None
        self.nli_tokenizer = None
        
        if EMBEDDING_AVAILABLE:
            try:
                self.embedding_model = SentenceTransformer(embedding_model_name)
            except Exception as e:
                print(f"Could not load embedding model {embedding_model_name}: {e}")
                
        if NLI_AVAILABLE:
            try:
                local_files_only = os.path.isdir(self.nli_model_name)
                self.nli_tokenizer = AutoTokenizer.from_pretrained(
                    self.nli_model_name, local_files_only=local_files_only
                )
                self.nli_model = AutoModelForSequenceClassification.from_pretrained(
                    self.nli_model_name, local_files_only=local_files_only
                )
            except Exception as e:
                print(f"Could not load NLI model {self.nli_model_name}: {e}")
    
    def extract_steps(self, text: str) -> List[str]:
        """Extract individual reasoning steps from text"""
        text = text.strip()
        if not text:
            return []
        
        # If the text does not contain explicit step markers, treat the whole paragraph as one step
        explicit_marker_regex = re.compile(
            r"(?im)^\s*(?:step\s+\d+|\d+\.\s+|\([a-z]\)\s+|\*\*\s*\w+\s*\*\*)"
        )
        if not explicit_marker_regex.search(text):
            return [text]
        
        # Split by common step indicators: "Step X", "step X", numbered lists, etc.
        step_patterns = [
            r"Step\s+\d+[:.\-]?",
            r"\d+\.\s+",  # "1. ", "2. ", etc.
            r"\([a-z]\)\s+",  # "(a) ", "(b) ", etc.
            r"\*\*\s*\w+\s*\*\*",  # "**Solution**", etc.
        ]
        
        # Try to split on patterns, keeping the pattern as reference
        lines = text.split('\n')
        steps = []
        current_step = ""
        
        has_explicit_markers = False
        for line in lines:
            line = line.strip()
            if not line:
                continue
                
            # Check if this line starts a new step
            is_new_step = any(re.search(pattern, line, re.IGNORECASE) for pattern in step_patterns)
            
            if is_new_step:
                has_explicit_markers = True
                if current_step:
                    steps.append(current_step.strip())
                current_step = line
            else:
                if current_step:
                    current_step += " " + line
                else:
                    current_step = line
        
        if current_step:
            steps.append(current_step.strip())
        
        # If explicit markers were detected but only one chunk produced, fall back to sentence splitting
        if has_explicit_markers and len(steps) <= 1:
            # Very basic sentence tokenization
            sentences = re.split(r'[.!?]+', text)
            steps = [s.strip() for s in sentences if s.strip()]
        
        return steps
    
    def encode_steps(self, steps: List[str]) -> Optional[np.ndarray]:
        """Encode a list of steps with the embedding model if available"""
        if not EMBEDDING_AVAILABLE or self.embedding_model is None or not steps:
            return None
        try:
            return self.embedding_model.encode(steps)
        except Exception as exc:
            print(f"Embedding encoding failed: {exc}")
            return None
    
    def build_similarity_matrix(
        self,
        pred_steps: List[str],
        ref_steps: List[str],
        pred_embeddings: Optional[np.ndarray] = None,
        ref_embeddings: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Create a semantic similarity matrix between predicted and reference steps"""
        if pred_embeddings is not None and ref_embeddings is not None:
            return cosine_similarity(pred_embeddings, ref_embeddings)
        
        similarity_matrix = np.zeros((len(pred_steps), len(ref_steps)))
        for i, pred_step in enumerate(pred_steps):
            for j, ref_step in enumerate(ref_steps):
                similarity_matrix[i, j] = self.calculate_semantic_similarity(pred_step, ref_step)
        return similarity_matrix
    
    def calculate_semantic_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts"""
        if self.embedding_model is not None:
            emb1 = self.embedding_model.encode([text1])
            emb2 = self.embedding_model.encode([text2])
            similarity = cosine_similarity(emb1, emb2)[0][0]
            return max(0.0, min(1.0, similarity))  # Normalize to [0,1]
        else:
            # Fallback: simple word overlap if embedding model not available
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            if not words1 and not words2:
                return 1.0
            if not words1 or not words2:
                return 0.0
            overlap = len(words1.intersection(words2))
            union = len(words1.union(words2))
            return overlap / union if union > 0 else 0.0
    
    def check_logical_consistency(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """Check logical consistency between two statements using NLI"""
        if self.nli_model is not None and self.nli_tokenizer is not None:
            try:
                inputs = self.nli_tokenizer(premise, hypothesis, truncation=True, 
                                          return_tensors="pt", padding=True)
                outputs = self.nli_model(**inputs)
                probs = outputs.logits.softmax(dim=-1)[0].tolist()
                
                labels = ["entailment", "neutral", "contradiction"]
                result = {label: prob for label, prob in zip(labels, probs)}
                return result
            except Exception as e:
                print(f"NLI model error: {e}")
        
        # Fallback: simple heuristics
        premise_lower = premise.lower()
        hypothesis_lower = hypothesis.lower()
        
        # Check for contradiction keywords in hypothesis given premise
        contradiction_keywords = ["not", "no", "never", "wrong", "incorrect", "false"]
        entailment_keywords = ["therefore", "thus", "so", "hence", "implies"]
        
        contradiction_score = 0.1  # Default low contradiction
        entailment_score = 0.1   # Default low entailment
        neutral_score = 0.8      # Default high neutral
        
        # Simple heuristics for contradiction
        if any(kw in hypothesis_lower for kw in contradiction_keywords):
            contradiction_score = 0.5
            neutral_score = 0.3
            entailment_score = 0.2
            
        # Simple heuristics for entailment
        if any(kw in hypothesis_lower for kw in entailment_keywords):
            entailment_score = 0.6
            contradiction_score = 0.1
            neutral_score = 0.3
        
        return {
            "entailment": entailment_score,
            "neutral": neutral_score,
            "contradiction": contradiction_score
        }
    
    def estimate_information_gain(self, embeddings: Optional[np.ndarray]) -> List[float]:
        """
        Estimate step-level information gain using cosine similarity with previous steps.
        High similarity with prior content indicates redundancy (low information gain).
        """
        if embeddings is None or len(embeddings) == 0:
            return []
        
        info_gains: List[float] = []
        for idx, current in enumerate(embeddings):
            if idx == 0:
                info_gains.append(1.0)  # First step assumed to introduce new context
                continue
            previous = embeddings[:idx]
            similarities = cosine_similarity([current], previous)[0]
            max_similarity = float(np.max(similarities)) if similarities.size else 0.0
            info_gain = max(0.0, 1.0 - max_similarity)
            info_gains.append(info_gain)
        return info_gains
    
    def align_steps(
        self,
        pred_steps: List[str],
        ref_steps: List[str],
        similarity_matrix: Optional[np.ndarray] = None
    ) -> StepAlignmentResult:
        """Align prediction steps with reference steps using dynamic programming (Needleman-Wunsch inspired)"""
        if not pred_steps or not ref_steps:
            return StepAlignmentResult(
                matched_pairs=[],
                pred_unmatched=list(range(len(pred_steps))),
                ref_unmatched=list(range(len(ref_steps))),
                alignment_score=0.0
            )
        
        # Create similarity matrix if not provided
        n_pred, n_ref = len(pred_steps), len(ref_steps)
        if similarity_matrix is None:
            similarity_matrix = self.build_similarity_matrix(pred_steps, ref_steps)
        
        # Use Needleman-Wunsch dynamic programming algorithm for optimal sequence alignment
        # Create DP table with scores
        dp = np.zeros((n_pred + 1, n_ref + 1))  # Add 1 for empty sequence
        # Initialize first row and column
        gap_penalty = -0.1  # Penalty for unmatched steps
        for i in range(1, n_pred + 1):
            dp[i][0] = dp[i-1][0] + gap_penalty
        for j in range(1, n_ref + 1):
            dp[0][j] = dp[0][j-1] + gap_penalty
        
        # Fill DP table
        for i in range(1, n_pred + 1):
            for j in range(1, n_ref + 1):
                match_score = dp[i-1][j-1] + similarity_matrix[i-1][j-1]  # Use similarity as match score
                delete_score = dp[i-1][j] + gap_penalty  # Skip prediction step
                insert_score = dp[i][j-1] + gap_penalty  # Skip reference step
                dp[i][j] = max(match_score, delete_score, insert_score)
        
        # Backtrack to find optimal alignment
        matched_pairs = []
        pred_unmatched = []
        ref_unmatched = []
        i, j = n_pred, n_ref
        
        while i > 0 or j > 0:
            if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + similarity_matrix[i-1][j-1]:
                # Match/mismatch
                matched_pairs.append((i-1, j-1))  # Store original indices
                i -= 1
                j -= 1
            elif i > 0 and dp[i][j] == dp[i-1][j] + gap_penalty:
                # Skip prediction step (pred step unmatched)
                pred_unmatched.append(i-1)
                i -= 1
            else:  # j > 0 and dp[i][j] == dp[i][j-1] + gap_penalty
                # Skip reference step (ref step unmatched)
                ref_unmatched.append(j-1)
                j -= 1
        
        # Reverse the lists since we backtracked
        matched_pairs.reverse()
        pred_unmatched.reverse()
        ref_unmatched.reverse()
        
        # Calculate alignment score
        if matched_pairs:
            avg_similarity = sum(similarity_matrix[i, j] for i, j in matched_pairs) / len(matched_pairs)
            coverage = len(matched_pairs) / max(n_ref, 1)  # Coverage of reference steps
            alignment_score = (avg_similarity + coverage) / 2
        else:
            alignment_score = 0.0
        
        return StepAlignmentResult(
            matched_pairs=matched_pairs,
            pred_unmatched=pred_unmatched,
            ref_unmatched=ref_unmatched,
            alignment_score=alignment_score
        )
    
    def detect_numerical_vs_symbolic_error(self, pred_step: str, ref_step: str) -> Tuple[float, float]:
        """Distinguish between numerical and symbolic (logical) errors"""
        # Check if both contain numbers
        pred_nums = re.findall(r'\d+\.?\d*', pred_step)
        ref_nums = re.findall(r'\d+\.?\d*', ref_step)
        
        # Calculate number overlap
        if pred_nums and ref_nums:
            pred_set = set(pred_nums)
            ref_set = set(ref_nums)
            if len(pred_set) > 0 or len(ref_set) > 0:
                num_overlap = len(pred_set.intersection(ref_set)) / max(len(pred_set), len(ref_set), 1)
                numerical_similarity = num_overlap
            else:
                numerical_similarity = 1.0  # No numbers to compare
        else:
            numerical_similarity = 1.0  # No numbers to compare
        
        # Calculate symbolic similarity (non-numeric content)
        pred_non_num = re.sub(r'\d+\.?\d*', '', pred_step).strip()
        ref_non_num = re.sub(r'\d+\.?\d*', '', ref_step).strip()
        
        if pred_non_num and ref_non_num:
            symbolic_similarity = self.calculate_semantic_similarity(pred_non_num, ref_non_num)
        else:
            symbolic_similarity = 1.0  # No non-numeric content to compare
        
        # Convert similarities to error scores (1 - similarity)
        numerical_error_score = 1 - numerical_similarity
        symbolic_error_score = 1 - symbolic_similarity
        
        return numerical_error_score, symbolic_error_score
    
    def evaluate_step_order(self, matched_pairs: List[Tuple[int, int]]) -> float:
        """Evaluate if the order of steps is preserved"""
        if len(matched_pairs) < 2:
            return 1.0  # Perfect order for 0 or 1 steps
        
        pred_indices = [pair[0] for pair in matched_pairs]
        ref_indices = [pair[1] for pair in matched_pairs]
        
        # Calculate Spearman correlation (simpler than Kendall tau)
        if len(pred_indices) != len(set(pred_indices)) or len(ref_indices) != len(set(ref_indices)):
            # Handle duplicate rankings
            return 0.5  # Default value when we can't compute correlation properly
        
        try:
            from scipy.stats import spearmanr
            corr, _ = spearmanr(pred_indices, ref_indices)
            if np.isnan(corr):
                return 0.5
            return (corr + 1) / 2  # Normalize to [0, 1] range where 1 is perfect
        except ImportError:
            # Manual simple correlation: check if order is preserved
            pred_sorted_indices = sorted(range(len(pred_indices)), key=lambda i: pred_indices[i])
            ref_sorted_indices = sorted(range(len(ref_indices)), key=lambda i: ref_indices[i])
            
            matching_positions = sum(1 for i, j in zip(pred_sorted_indices, ref_sorted_indices) if i == j)
            return matching_positions / len(pred_indices)
    
    def fast_approximate_score(self, pred_steps: List[str], ref_steps: List[str], 
                              final_answer_correct: bool = False) -> float:
        """Fast approximate scoring for real-time evaluation (dual-channel approach)"""
        if not pred_steps or not ref_steps:
            return 1.0 if ref_steps else 0.0  # If ref exists but pred doesn't, it's maximally absurd
        
        # Fast semantic similarity using embeddings (as per documentation recommendation)
        pred_embeddings = self.encode_steps(pred_steps)
        ref_embeddings = self.encode_steps(ref_steps)
        overall_bert_similarity: Optional[float] = None
        
        if BERTSCORE_AVAILABLE:
            try:
                _, _, f1 = bert_score(
                    [" ".join(pred_steps)],
                    [" ".join(ref_steps)],
                    model_type="roberta-large",
                    verbose=False
                )
                overall_bert_similarity = float(f1.mean().item())
            except Exception as exc:
                print(f"BERTScore failed, falling back to embeddings: {exc}")
        
        if pred_embeddings is not None and ref_embeddings is not None:
            similarity_matrix = cosine_similarity(pred_embeddings, ref_embeddings)
            pred_matches = np.max(similarity_matrix, axis=1)
            ref_matches = np.max(similarity_matrix, axis=0)
            avg_pred_similarity = float(np.mean(pred_matches)) if pred_matches.size else 0.0
            avg_ref_coverage = float(np.mean(ref_matches)) if ref_matches.size else 0.0
        else:
            # Fallback to simple method if embeddings not available
            pred_similarities = []
            for pred_step in pred_steps:
                best_sim = max([self.calculate_semantic_similarity(pred_step, ref_step) 
                               for ref_step in ref_steps] or [0.0])
                pred_similarities.append(best_sim)
            
            ref_coverages = []
            for ref_step in ref_steps:
                best_sim = max([self.calculate_semantic_similarity(ref_step, pred_step) 
                               for pred_step in pred_steps] or [0.0])
                ref_coverages.append(best_sim)
            
            avg_pred_similarity = float(np.mean(pred_similarities)) if pred_similarities else 0.0
            avg_ref_coverage = float(np.mean(ref_coverages)) if ref_coverages else 0.0
        
        # Blend BERTScore signal when available to stay faithful to the design doc
        if overall_bert_similarity is not None:
            semantic_proxy = 0.5 * avg_pred_similarity + 0.5 * overall_bert_similarity
        else:
            semantic_proxy = avg_pred_similarity
        
        # Calculate fast approximations of the key dimensions:
        # 1. Semantic content difference
        semantic_difference = 1 - semantic_proxy
        # 2. Coverage of reference steps  
        coverage_gap = 1 - avg_ref_coverage
        # 3. Final answer penalty
        final_answer_penalty = 0.3 if not final_answer_correct else 0.0
        
        # Combine metrics with weights tuned for speed
        # Focus on semantic similarity and coverage as main indicators
        fast_absurdity_score = (
            0.4 * semantic_difference +     # 40% weight to semantic similarity
            0.3 * coverage_gap +            # 30% weight to reference coverage
            0.3 * final_answer_penalty     # 30% weight to final answer
        )
        
        return min(1.0, max(0.0, fast_absurdity_score))  # Clamp to [0, 1]
    
    def fine_structure_analysis(self, pred_steps: List[str], ref_steps: List[str], 
                               final_answer_correct: bool = False) -> CotEvaluationResult:
        """Comprehensive evaluation for offline analysis following the six-dimensional approach"""
        # Pre-compute embeddings and similarity structures for reuse
        pred_embeddings = self.encode_steps(pred_steps)
        ref_embeddings = self.encode_steps(ref_steps)
        if pred_embeddings is not None and ref_embeddings is not None:
            similarity_matrix = cosine_similarity(pred_embeddings, ref_embeddings)
        else:
            similarity_matrix = None
        
        # Align steps
        alignment_result = self.align_steps(pred_steps, ref_steps, similarity_matrix)
        primary_error_step: Optional[int] = None
        primary_error_reason: Optional[str] = None
        
        # Estimate information gain per step (used for redundancy analysis)
        information_gain = self.estimate_information_gain(pred_embeddings)
        
        # 1. Semantic Content Difference (ROSCOE-style semantic alignment)
        # Measure how well prediction covers reference content
        if alignment_result.matched_pairs:
            if similarity_matrix is not None:
                matched_similarities = [float(similarity_matrix[i, j]) for i, j in alignment_result.matched_pairs]
            else:
                matched_similarities = [self.calculate_semantic_similarity(
                    pred_steps[i], ref_steps[j]) for i, j in alignment_result.matched_pairs]
            avg_content_similarity = sum(matched_similarities) / len(matched_similarities)
            semantic_diff_score = 1 - avg_content_similarity
        else:
            semantic_diff_score = 1.0  # Maximum difference if no matches
        
        # Also check overall coverage
        coverage_ratio = len(alignment_result.matched_pairs) / max(len(ref_steps), 1)
        coverage_penalty = 1 - coverage_ratio
        
        # Combine semantic similarity and coverage
        semantic_difference = (semantic_diff_score + coverage_penalty) / 2
        
        # 2. Step Structural Integrity (coverage and redundancy)
        # Check standard solution steps that are covered by prediction
        coverage_score = len(alignment_result.matched_pairs) / max(len(ref_steps), 1)
        # Check prediction steps that don't match reference (redundancy)
        redundancy_rate = len(alignment_result.pred_unmatched) / max(len(pred_steps), 1) if pred_steps else 0
        avg_information_gain = (sum(information_gain) / len(information_gain)) if information_gain else 1.0
        redundant_step_ratio = (
            sum(1 for gain in information_gain if gain < 0.15) / len(information_gain)
        ) if information_gain else 0.0
        if alignment_result.ref_unmatched and primary_error_step is None:
            primary_error_step = None
            primary_error_reason = "missing_reference_steps"
        elif alignment_result.pred_unmatched and primary_error_step is None:
            primary_error_step = alignment_result.pred_unmatched[0]
            primary_error_reason = "unmatched_prediction_step"
        elif redundant_step_ratio > 0.5 and primary_error_step is None:
            primary_error_step = alignment_result.pred_unmatched[0] if alignment_result.pred_unmatched else 0
            primary_error_reason = "redundant_steps"
        
        # 3. Step Order Deviation
        order_score = self.evaluate_step_order(alignment_result.matched_pairs)
        step_order_deviation = 1 - order_score  # Higher value = more deviation
        
        # 4. Logical Inference Correctness (ReCEval-style internal consistency)
        # Check if each prediction step follows from previous content
        logical_errors = 0
        contradiction_steps = []
        
        for i in range(1, len(pred_steps)):
            # Check if step i logically follows from all previous steps
            prev_context = " ".join(pred_steps[:i])
            consistency = self.check_logical_consistency(prev_context, pred_steps[i])
            # If contradiction detected, this step is illogical
            if consistency.get('contradiction', 0) > 0.5:
                logical_errors += 1
                contradiction_steps.append(i)
                if primary_error_step is None:
                    primary_error_step = i
                    primary_error_reason = "logical_contradiction"
        
        # Also check if matched pairs are logically consistent
        alignment_logical_errors = 0
        for pred_idx, ref_idx in alignment_result.matched_pairs:
            # Check if prediction step is consistent with reference step given context
            context = " ".join(ref_steps[:ref_idx]) if ref_idx > 0 else ""
            pred_step = pred_steps[pred_idx]
            ref_step = ref_steps[ref_idx]
            
            # Check if prediction step contradicts reference context
            if context.strip():
                consistency = self.check_logical_consistency(context, pred_step)
                if consistency.get('contradiction', 0) > 0.5:
                    alignment_logical_errors += 1
                    if primary_error_step is None:
                        primary_error_step = pred_idx
                        primary_error_reason = "contradicts_reference"
        
        logical_inconsistency = (logical_errors + alignment_logical_errors) / max(len(pred_steps), 1)
        
        # 5. Numerical vs Symbolic Error Analysis
        # Distinguish between calculation errors and logical/formula errors
        numerical_errors = 0
        symbolic_errors = 0
        valid_comparisons = 0
        
        max_symbolic_severity = -1.0
        for pred_idx, ref_idx in alignment_result.matched_pairs:
            num_error, sym_error = self.detect_numerical_vs_symbolic_error(
                pred_steps[pred_idx], ref_steps[ref_idx]
            )
            numerical_errors += num_error
            symbolic_errors += sym_error
            valid_comparisons += 1
            if sym_error > max_symbolic_severity:
                max_symbolic_severity = sym_error
                if sym_error > 0.4 and primary_error_step is None:
                    primary_error_step = pred_idx
                    primary_error_reason = "symbolic_mismatch"
        
        if valid_comparisons > 0:
            numerical_error_rate = numerical_errors / valid_comparisons
            symbolic_error_rate = symbolic_errors / valid_comparisons
        else:
            numerical_error_rate = 0
            symbolic_error_rate = 0

        # 6. Final Answer Consistency (high penalty for wrong answers)
        final_answer_penalty = 0.0 if final_answer_correct else 0.5  # Significant penalty for wrong final answer
        
        # Calculate final components based on the six dimensions from documentation
        components = {
            'semantic_content_difference': semantic_difference,
            'step_matching_coverage': 1 - coverage_score,  # Higher = lower coverage = more absurd
            'unmatched_step_ratio': redundancy_rate,
            'information_redundancy': 1 - avg_information_gain,
            'redundant_step_ratio': redundant_step_ratio,
            'step_order_deviation': step_order_deviation,
            'logical_inconsistency': logical_inconsistency,
            'numerical_error_rate': numerical_error_rate,
            'symbolic_error_rate': symbolic_error_rate,
            'final_answer_penalty': final_answer_penalty
        }
        
        # Weighted combination for final absurdity score
        # Based on documentation: "assign highest weight to final answer errors and key step omissions"
        weights = {
            'semantic_content_difference': 0.12,
            'step_matching_coverage': 0.18,  # Missing core steps hurts most
            'unmatched_step_ratio': 0.06,
            'information_redundancy': 0.05,
            'redundant_step_ratio': 0.03,
            'step_order_deviation': 0.07,
            'logical_inconsistency': 0.2,
            'numerical_error_rate': 0.04,
            'symbolic_error_rate': 0.1,
            'final_answer_penalty': 0.15
        }
        
        # Ensure weights sum to 1.0
        total_weight = sum(weights.values())
        weights = {k: v/total_weight for k, v in weights.items()}
        
        absurdity_score = sum(components[k] * weights[k] for k in components.keys())
        absurdity_score = min(1.0, max(0.0, absurdity_score))  # Clamp to [0, 1]
        
        # Per-step evaluations
        step_evaluations = []
        for i, step in enumerate(pred_steps):
            is_matched = i in [p[0] for p in alignment_result.matched_pairs]
            
            # Find the matching reference step if any
            matching_ref_idx = None
            for pred_idx, ref_idx in alignment_result.matched_pairs:
                if pred_idx == i:
                    matching_ref_idx = ref_idx
                    break
            
            # Calculate semantic similarity to matching reference step
            semantic_similarity = 0.0
            if matching_ref_idx is not None:
                semantic_similarity = self.calculate_semantic_similarity(step, ref_steps[matching_ref_idx])
            else:
                # Find best matching reference step if not aligned
                best_sim = 0
                for ref_step in ref_steps:
                    sim = self.calculate_semantic_similarity(step, ref_step)
                    best_sim = max(best_sim, sim)
                semantic_similarity = best_sim
            
            # Check logical consistency with previous steps
            prev_context = " ".join(pred_steps[:i]) if i > 0 else ""
            logical_consistency = 1.0
            if prev_context:
                consistency = self.check_logical_consistency(prev_context, step)
                logical_consistency = 1 - consistency.get('contradiction', 0)  # Higher = more consistent
            
            step_info = {
                'index': i,
                'text': step,
                'is_matched': is_matched,
                'semantic_similarity': semantic_similarity,
                'logical_consistency': logical_consistency,
                'is_contradiction': i in contradiction_steps,
                'matching_ref_index': matching_ref_idx,
                'information_gain': information_gain[i] if i < len(information_gain) else None
            }
            step_evaluations.append(step_info)
        
        return CotEvaluationResult(
            absurdity_score=absurdity_score,
            components=components,
            step_evaluations=step_evaluations,
            alignment_result=alignment_result,
            primary_error_step=primary_error_step,
            primary_error_reason=primary_error_reason
        )
    
    def evaluate(self, 
                 predicted_cot: str, 
                 reference_cot: str, 
                 final_answer_correct: bool = False,
                 use_fast: bool = False) -> CotEvaluationResult:
        """
        Main evaluation method
        
        Args:
            predicted_cot: The Chain of Thought from the model being evaluated
            reference_cot: The reference (correct) Chain of Thought
            final_answer_correct: Whether the final answer is correct
            use_fast: Whether to use fast approximate scoring or comprehensive analysis
            
        Returns:
            CotEvaluationResult containing the absurdity score and detailed analysis
        """
        pred_steps = self.extract_steps(predicted_cot)
        ref_steps = self.extract_steps(reference_cot)
        
        if use_fast:
            fast_score = self.fast_approximate_score(pred_steps, ref_steps, final_answer_correct)
            return CotEvaluationResult(
                absurdity_score=fast_score,
                components={'fast_approximate_score': fast_score},
                step_evaluations=[],
                alignment_result=None,
                primary_error_step=None,
                primary_error_reason=None
            )
        else:
            return self.fine_structure_analysis(pred_steps, ref_steps, final_answer_correct)
