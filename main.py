"""
Entry point for the new math-verifier system.

This script demonstrates the usage of the CoT-based math verifier that evaluates
reasoning processes rather than just final answers.
"""

from src.math_verifier import MathVerifier
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description='Math Verifier: Evaluate Chain of Thought reasoning processes')
    parser.add_argument('--predicted-cot', type=str, required=True, 
                        help='Predicted Chain of Thought to evaluate')
    parser.add_argument('--reference-cot', type=str, required=True,
                        help='Reference (correct) Chain of Thought')
    parser.add_argument('--fast', action='store_true',
                        help='Use fast approximate scoring instead of comprehensive analysis')
    parser.add_argument('--verbose', action='store_true',
                        help='Show detailed analysis')
    parser.add_argument('--confidence-file', type=str,
                        help='JSON file containing model confidence data')
    
    args = parser.parse_args()
    
    # Load confidence data if provided
    confidence_data = None
    if args.confidence_file:
        with open(args.confidence_file, 'r') as f:
            confidence_data = json.load(f)
    
    # Initialize verifier
    verifier = MathVerifier()
    
    # Perform verification
    result = verifier.verify(
        predicted_cot=args.predicted_cot,
        reference_cot=args.reference_cot,
        use_fast=args.fast,
        verbose=args.verbose,
        confidence_data=confidence_data
    )
    
    # Print results
    print("Math Verifier Results:")
    print(f"Wrongness Score: {result['wrongness_score']:.3f}")
    print(f"Reasoning Absurdity: {result['reasoning_absurdity']:.3f}")
    print(f"Final Answer Correct: {result['final_answer_correct']}")
    print(f"Predicted Answer: {result['predicted_answer']}")
    print(f"Reference Answer: {result['reference_answer']}")
    primary_step = result.get('primary_error_step')
    primary_reason = result.get('primary_error_reason')
    if primary_reason is not None:
        print(f"Primary Error: {primary_reason} (step {primary_step})")
    
    if args.verbose:
        print("\nDetailed Analysis:")
        print(f"COT Components: {result['cot_components']}")
        print(f"Confidence Used: {result.get('confidence_used', False)}")


if __name__ == "__main__":
    # Example usage without command line args
    print("Math Verifier - CoT Based Evaluation System")
    print("="*50)
    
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
    
    print("Testing good solution:")
    result_good = verifier.verify(good_predicted_cot, reference_cot, verbose=True)
    print(f"Wrongness Score: {result_good['wrongness_score']:.3f}")
    print(f"Reasoning Absurdity: {result_good['reasoning_absurdity']:.3f}")
    print(f"Answer Correct: {result_good['final_answer_correct']}")
    if result_good.get('primary_error_reason'):
        print(f"Primary Error: {result_good['primary_error_reason']} at step {result_good['primary_error_step']}")
    print()
    
    print("Testing bad solution:")
    result_bad = verifier.verify(bad_predicted_cot, reference_cot, verbose=True)
    print(f"Wrongness Score: {result_bad['wrongness_score']:.3f}")
    print(f"Reasoning Absurdity: {result_bad['reasoning_absurdity']:.3f}")
    print(f"Answer Correct: {result_bad['final_answer_correct']}")
    if result_bad.get('primary_error_reason'):
        print(f"Primary Error: {result_bad['primary_error_reason']} at step {result_bad['primary_error_step']}")
    print()
    
    print("Comparison:")
    improvement_factor = result_bad['wrongness_score'] / (result_good['wrongness_score'] + 0.001)
    print(f"Good solution is {improvement_factor:.1f}x less wrong than bad solution")
    
    print("\n" + "="*50)
    print("To use from command line:")
    print("python main.py --predicted-cot 'your predicted chain of thought' --reference-cot 'reference chain of thought'")
