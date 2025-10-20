"""
Mathematical Expression Evaluator

This module handles symbolic math comparison and validation as described in your documentation.
It uses SymPy for mathematical expression comparison and implements the mathematical evaluation
components needed for the CoT evaluation system.
"""

import re
from typing import Dict, List, Tuple, Optional
from sympy import sympify, simplify, latex, parse_expr, expand, factor
from sympy.parsing.latex import parse_latex
import warnings
warnings.filterwarnings("ignore")


class MathExpressionEvaluator:
    """Evaluator for mathematical expressions and formulas"""
    
    def __init__(self):
        pass
    
    def _parse_expression(self, cleaned_expr: str, original_expr: str):
        """Parse an expression string using SymPy, with LaTeX fallback when needed."""
        try:
            return sympify(cleaned_expr)
        except Exception:
            pass
        try:
            return parse_latex(original_expr)
        except Exception:
            return None
    
    def normalize_math_expression(self, expr_str: str) -> str:
        """Normalize a mathematical expression string for comparison"""
        # Remove common formatting
        expr_str = expr_str.strip()
        
        # Handle LaTeX-style formatting
        expr_str = re.sub(r'\\left|\\right', '', expr_str)  # Remove \left, \right
        expr_str = expr_str.replace('{', '').replace('}', '')  # Remove braces for powers/indices
        expr_str = expr_str.replace(r'\cdot', '*')  # Replace \cdot with multiplication
        expr_str = expr_str.replace(r'\times', '*')  # Replace \times with multiplication
        expr_str = expr_str.replace(r'\frac', '/')   # Replace \frac with division (simplified)
        
        # Normalize common functions
        expr_str = re.sub(r'\\sin', 'sin', expr_str, flags=re.IGNORECASE)
        expr_str = re.sub(r'\\cos', 'cos', expr_str, flags=re.IGNORECASE)
        expr_str = re.sub(r'\\tan', 'tan', expr_str, flags=re.IGNORECASE)
        expr_str = re.sub(r'\\log', 'log', expr_str, flags=re.IGNORECASE)
        expr_str = re.sub(r'\\ln', 'log', expr_str, flags=re.IGNORECASE)  # ln is natural log
        expr_str = re.sub(r'\\sqrt', 'sqrt', expr_str, flags=re.IGNORECASE)
        
        # Handle power notation
        expr_str = re.sub(r'(\w+)\\wedge(\w+)', r'\1**\2', expr_str)  # a\wedge b -> a**b
        expr_str = re.sub(r'(\w+)\^(\w+)', r'\1**\2', expr_str)       # a^b -> a**b
        
        # Normalize spaces around operators
        expr_str = re.sub(r'\s*([+\-*/=<>])\s*', r' \1 ', expr_str)
        
        return expr_str.strip()
    
    def are_expressions_equivalent(self, expr1_str: str, expr2_str: str) -> bool:
        """Check if two mathematical expressions are symbolically equivalent"""
        try:
            # Use the recommended SymPy approach from documentation
            # Calculate difference and simplify to check if it's zero
            expr1_clean = self.normalize_math_expression(expr1_str)
            expr2_clean = self.normalize_math_expression(expr2_str)
            
            # Parse both expressions
            expr1 = self._parse_expression(expr1_clean, expr1_str)
            expr2 = self._parse_expression(expr2_clean, expr2_str)
            
            if expr1 is None or expr2 is None:
                raise ValueError("Failed to parse expressions")
            
            # Check if they are mathematically equivalent by simplifying their difference
            diff = simplify(expr1 - expr2)
            if diff == 0:
                return True
                
            # If simple simplification doesn't work, try other transformations
            # Expand both expressions and compare
            expanded_diff = simplify(expand(expr1 - expr2))
            if expanded_diff == 0:
                return True
                
            # Factor the difference
            factored_diff = simplify(factor(expr1 - expr2))
            if factored_diff == 0:
                return True
                
            # They're not equivalent
            return False
        except Exception as e:
            # print(f"Expression comparison error: {e}")  # For debugging
            # If parsing fails, fall back to string comparison
            return expr1_str.strip() == expr2_str.strip()
    
    def extract_math_expressions(self, text: str) -> List[str]:
        """Extract mathematical expressions from text"""
        # Look for LaTeX-style expressions
        latex_patterns = [
            r'\$(.*?)\$',        # Inline math: $...$
            r'\$\$(.*?)\$\$',    # Display math: $$...$$
            r'\\\((.*?)\\\)',    # Alternative inline: \(...\)
            r'\\\[(.*?)\\\]',    # Alternative display: \[...\]
        ]
        
        expressions = []
        for pattern in latex_patterns:
            matches = re.findall(pattern, text)
            expressions.extend(matches)
        
        # Remove duplicates while preserving order
        unique_expressions = []
        for expr in expressions:
            if expr not in unique_expressions:
                unique_expressions.append(expr)
        
        return unique_expressions
    
    def compare_expressions_in_steps(self, pred_step: str, ref_step: str) -> Tuple[float, float]:
        """Compare mathematical expressions in two reasoning steps"""
        pred_exprs = self.extract_math_expressions(pred_step)
        ref_exprs = self.extract_math_expressions(ref_step)
        
        # Compare extracted expressions
        if not pred_exprs and not ref_exprs:
            return 0.0, 0.0  # No expressions to compare
        
        # Calculate expression similarity
        correct_exprs = 0
        total_exprs = max(len(pred_exprs), len(ref_exprs))
        
        for pred_expr in pred_exprs:
            for ref_expr in ref_exprs:
                if self.are_expressions_equivalent(pred_expr, ref_expr):
                    correct_exprs += 1
                    break
        
        # Calculate numerical similarity (numbers and constants)
        pred_nums = re.findall(r'\d+\.?\d*', pred_step)
        ref_nums = re.findall(r'\d+\.?\d*', ref_step)
        
        if not pred_nums and not ref_nums:
            num_similarity = 1.0
        elif not pred_nums or not ref_nums:
            num_similarity = 0.0
        else:
            # Count matching numbers (simplified approach)
            pred_nums_set = set(pred_nums)
            ref_nums_set = set(ref_nums)
            matching_nums = len(pred_nums_set.intersection(ref_nums_set))
            num_similarity = matching_nums / max(len(pred_nums_set), len(ref_nums_set), 1)
        
        expr_similarity = correct_exprs / total_exprs if total_exprs > 0 else 1.0
        
        return 1 - num_similarity, 1 - expr_similarity  # Return error rates (1 - similarity)


class MathEvaluator:
    """Main evaluator combining CoT reasoning and mathematical validation"""
    
    def __init__(self):
        self.math_expr_evaluator = MathExpressionEvaluator()
    
    def extract_final_answer(self, cot_text: str) -> str:
        """Extract the final answer from a Chain of Thought"""
        # Look for common patterns indicating the final answer
        patterns = [
            r'answer is[:\s]*([^\n.]+)',
            r'therefore.*?([^\n.]+)',
            r'thus.*?([^\n.]+)',
            r'finally.*?([^\n.]+)',
            r'so.*?([^\n.]+)',
            r'\\boxed\{([^}]*)\}',  # LaTeX boxed answer
            r'####\s*(.+)',  # Common in GSM8K
        ]
        
        for pattern in patterns:
            matches = re.findall(pattern, cot_text, re.IGNORECASE)
            if matches:
                # Return the most likely final answer
                return matches[-1].strip()  # Return the last match (most likely final)
        
        # If no specific pattern matched, return the last sentence
        sentences = re.split(r'[.!?]+', cot_text)
        for sentence in reversed(sentences):
            sentence = sentence.strip()
            if sentence and any(word in sentence.lower() for word in ['answer', 'result', 'therefore', 'thus', 'finally', 'so']):
                # Attempt to extract the trailing clause after the keyword
                lowered = sentence.lower()
                for keyword in ['answer', 'result', 'therefore', 'thus', 'finally', 'so']:
                    if keyword in lowered:
                        idx = lowered.rfind(keyword)
                        fragment = sentence[idx + len(keyword):].strip(" :,-")
                        return fragment if fragment else sentence
                return sentence
        
        # As a fallback, return the very last line
        lines = [line.strip() for line in cot_text.split('\n') if line.strip()]
        if lines:
            return lines[-1]
        
        return ""
    
    def evaluate_math_correctness(self, predicted_cot: str, reference_cot: str) -> Dict[str, float]:
        """Evaluate the mathematical correctness of reasoning"""
        # Extract final answers
        pred_answer = self.extract_final_answer(predicted_cot)
        ref_answer = self.extract_final_answer(reference_cot)
        
        # Check if final answers match
        try:
            answers_match = self.math_expr_evaluator.are_expressions_equivalent(pred_answer, ref_answer)
        except:
            # Fall back to string similarity if expression comparison fails
            if pred_answer and ref_answer:
                answers_match = pred_answer.strip().lower() == ref_answer.strip().lower()
            else:
                answers_match = (not pred_answer) and (not ref_answer)
        
        # Extract and compare mathematical expressions throughout the reasoning
        pred_exprs = self.math_expr_evaluator.extract_math_expressions(predicted_cot)
        ref_exprs = self.math_expr_evaluator.extract_math_expressions(reference_cot)
        
        # Calculate expression accuracy
        correct_expressions = 0
        total_expressions = max(len(pred_exprs), len(ref_exprs))
        
        for pred_expr in pred_exprs:
            for ref_expr in ref_exprs:
                if self.math_expr_evaluator.are_expressions_equivalent(pred_expr, ref_expr):
                    correct_expressions += 1
                    break
        
        expression_accuracy = correct_expressions / total_expressions if total_expressions > 0 else 1.0
        final_answer_correct = float(answers_match)
        
        return {
            'final_answer_correct': final_answer_correct,
            'expression_accuracy': expression_accuracy,
            'predicted_answer': pred_answer,
            'reference_answer': ref_answer
        }
