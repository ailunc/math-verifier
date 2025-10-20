"""
Main Math Verifier System

This module combines the Chain of Thought evaluator with mathematical expression evaluation
to create the complete math-verifier that focuses on the reasoning process rather than just
the final answer, as requested in your requirements.
"""

from typing import Dict, List, Tuple, Optional
from .cot_evaluator import CotEvaluator, CotEvaluationResult
from .math_evaluator import MathEvaluator
from .confidence_evaluator import ModelConfidenceEvaluator, integrate_confidence_in_verifier
import numpy as np


class MathVerifier:
    """
    Main verifier system that evaluates mathematical reasoning processes (CoT) with focus on 
    the "absurdity" of the reasoning process rather than just the final answer.
    
    Implements the dual-channel architecture from your documentation:
    - Fast Approximate Scorer: For real-time evaluation during RL training
    - Fine Structure Analyzer: For comprehensive offline analysis
    
    The system evaluates three key components: final answer, reasoning process, 
    and model confidence, combining them into a weighted wrongness score.
    """
    
    def __init__(self):
        """Initialize the math verifier with CoT, math, and confidence evaluators"""
        self.cot_evaluator = CotEvaluator()
        self.math_evaluator = MathEvaluator()
        self.confidence_evaluator = ModelConfidenceEvaluator()
        
        # Default weights for combining components
        self.weights = {
            'reasoning_process': 0.45,
            'final_answer': 0.4,
            'model_confidence': 0.15
        }
    
    def evaluate_reasoning_process(self, 
                                  predicted_cot: str, 
                                  reference_cot: str, 
                                  final_answer_correct: bool = False,
                                  use_fast: bool = False) -> CotEvaluationResult:
        """
        Evaluate the Chain of Thought reasoning process
        
        Args:
            predicted_cot: The predicted Chain of Thought
            reference_cot: The reference (correct) Chain of Thought
            final_answer_correct: Whether the final answer is correct
            use_fast: Whether to use fast approximate scoring or comprehensive analysis
            
        Returns:
            CotEvaluationResult with absurdity score and detailed analysis
        """
        return self.cot_evaluator.evaluate(
            predicted_cot=predicted_cot,
            reference_cot=reference_cot,
            final_answer_correct=final_answer_correct,
            use_fast=use_fast
        )
    
    def evaluate_final_answer(self, predicted_cot: str, reference_cot: str) -> Dict[str, float]:
        """
        Evaluate the final answer extraction and correctness
        
        Args:
            predicted_cot: The predicted Chain of Thought 
            reference_cot: The reference (correct) Chain of Thought
            
        Returns:
            Dictionary with final answer evaluation metrics
        """
        return self.math_evaluator.evaluate_math_correctness(predicted_cot, reference_cot)
    
    def calculate_wrongness_score(self, 
                                 cot_result: CotEvaluationResult,
                                 final_answer_metrics: Dict[str, float]) -> float:
        """
        Calculate the final wrongness score by combining reasoning and answer components
        
        Args:
            cot_result: Result from CoT evaluation
            final_answer_metrics: Metrics from final answer evaluation
            
        Returns:
            Combined wrongness score (0.0 to 1.0, where 1.0 is most wrong)
        """
        # Extract components for wrongness calculation
        reasoning_wrongness = cot_result.absurdity_score
        answer_wrongness = 1.0 - final_answer_metrics['final_answer_correct']  # 0 if correct, 1 if wrong
        
        # Weighted combination
        wrongness_score = (
            self.weights['reasoning_process'] * reasoning_wrongness +
            self.weights['final_answer'] * answer_wrongness
        )
        
        return min(1.0, max(0.0, wrongness_score))  # Clamp to [0, 1]
    
    def verify(self, 
               predicted_cot: str, 
               reference_cot: str, 
               use_fast: bool = False,
               verbose: bool = False,
               confidence_data: Optional[Dict] = None) -> Dict:
        """
        Main verification method that combines all evaluation components
        
        Args:
            predicted_cot: The Chain of Thought to evaluate
            reference_cot: The reference correct Chain of Thought
            use_fast: Whether to use fast approximate evaluation
            verbose: Whether to return detailed analysis
            confidence_data: Optional model confidence information
            
        Returns:
            Dictionary containing the wrongness score and optional detailed analysis
        """
        # First evaluate the final answer to determine correctness
        final_answer_metrics = self.evaluate_final_answer(predicted_cot, reference_cot)
        
        # Then evaluate the reasoning process
        cot_result = self.evaluate_reasoning_process(
            predicted_cot=predicted_cot,
            reference_cot=reference_cot,
            final_answer_correct=bool(final_answer_metrics['final_answer_correct']),
            use_fast=use_fast
        )
        
        # Calculate the combined wrongness score
        wrongness_score = self.calculate_wrongness_score(cot_result, final_answer_metrics)
        
        result = {
            'wrongness_score': wrongness_score,
            'reasoning_absurdity': cot_result.absurdity_score,
            'final_answer_correct': bool(final_answer_metrics['final_answer_correct']),
            'predicted_answer': final_answer_metrics['predicted_answer'],
            'reference_answer': final_answer_metrics['reference_answer'],
            'primary_error_step': cot_result.primary_error_step,
            'primary_error_reason': cot_result.primary_error_reason
        }
        
        # Integrate confidence if provided
        if confidence_data is not None:
            result = integrate_confidence_in_verifier(result, confidence_data, self.weights['model_confidence'])
        
        if verbose:
            result.update({
                'cot_components': cot_result.components,
                'step_evaluations': cot_result.step_evaluations,
                'alignment_result': cot_result.alignment_result,
                'final_answer_metrics': final_answer_metrics,
                'confidence_used': confidence_data is not None
            })
        
        return result
    
    def batch_verify(self, 
                     predicted_cots: List[str], 
                     reference_cots: List[str], 
                     use_fast: bool = False) -> List[Dict]:
        """
        Verify multiple Chain of Thoughts at once
        
        Args:
            predicted_cots: List of predicted Chain of Thoughts
            reference_cots: List of reference correct Chain of Thoughts
            use_fast: Whether to use fast approximate evaluation
            
        Returns:
            List of verification results
        """
        results = []
        for pred_cot, ref_cot in zip(predicted_cots, reference_cots):
            result = self.verify(pred_cot, ref_cot, use_fast=use_fast)
            results.append(result)
        return results


# Example usage and testing
def example_usage():
    """Example of how to use the MathVerifier"""
    
    # Example problem and solutions
    reference_cot = """
    Step 1: The problem asks for the minimum value of (x + y)(y + z) given xyz(x + y + z) = 1.
    Step 2: By AM-GM inequality: (x + y)/2 ≥ √(xy), so x + y ≥ 2√(xy).
    Step 3: Similarly, y + z ≥ 2√(yz).
    Step 4: Therefore (x + y)(y + z) ≥ 4√(xy)√(yz) = 4y√(xz).
    Step 5: From the constraint xyz(x + y + z) = 1, we know x + y + z = 1/(xyz).
    Step 6: Using calculus or further inequalities, we find the minimum occurs when x = z and y = x√2.
    Step 7: Substituting, the minimum value is 4.
    """
    
    # Good solution
    good_predicted_cot = """
    Step 1: We need to minimize (x + y)(y + z) with the constraint xyz(x + y + z) = 1.
    Step 2: Apply AM-GM: x + y ≥ 2√(xy) and y + z ≥ 2√(yz).
    Step 3: So (x + y)(y + z) ≥ 4√(xy)√(yz) = 4y√(xz).
    Step 4: Using the constraint, we can optimize to find minimum = 4.
    """
    
    # Bad solution (absurd reasoning)
    bad_predicted_cot = """
    Step 1: This is a geometry problem about triangles.
    Step 2: Let's apply Pythagorean theorem to get a^2 + b^2 = c^2.
    Step 3: Since xyz = 1, we have x = 1/(yz).
    Step 4: Substituting randomly, answer is 10.
    """
    
    # Initialize the verifier
    verifier = MathVerifier()
    
    # Test good solution
    print("Testing good solution:")
    result_good = verifier.verify(good_predicted_cot, reference_cot, verbose=True)
    print(f"Wrongness Score: {result_good['wrongness_score']:.3f}")
    print(f"Reasoning Absurdity: {result_good['reasoning_absurdity']:.3f}")
    print(f"Answer Correct: {result_good['final_answer_correct']}")
    print()
    
    # Test bad solution
    print("Testing bad solution:")
    result_bad = verifier.verify(bad_predicted_cot, reference_cot, verbose=True)
    print(f"Wrongness Score: {result_bad['wrongness_score']:.3f}")
    print(f"Reasoning Absurdity: {result_bad['reasoning_absurdity']:.3f}")
    print(f"Answer Correct: {result_bad['final_answer_correct']}")
    print()
    
    # Compare results
    print("Comparison:")
    print(f"Good solution is {result_bad['wrongness_score'] / (result_good['wrongness_score'] + 0.01):.1f}x less wrong than bad solution")


if __name__ == "__main__":
    example_usage()
