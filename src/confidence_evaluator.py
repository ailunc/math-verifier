"""
Model Confidence Evaluator

This module handles the evaluation of model confidence as the third component in the 
weighted scoring system. In the current implementation, we'll provide a framework for
incorporating model confidence when available from the model generating the Chain of Thought.
"""

from typing import Dict, List, Optional, Union
import numpy as np


class ModelConfidenceEvaluator:
    """
    Evaluator for model confidence scores that can be incorporated into the wrongness scoring.
    
    In a full implementation, this would interface with models that output confidence scores
    along with their Chain of Thought. For now, we provide utility methods to handle
    confidence information when available.
    """
    
    def __init__(self):
        pass
    
    def process_confidence_scores(self, 
                                 confidence_list: List[float], 
                                 method: str = 'average') -> float:
        """
        Process a list of confidence scores from a model's reasoning steps
        
        Args:
            confidence_list: List of confidence scores for each reasoning step
            method: How to aggregate confidence scores ('average', 'min', 'max', 'weighted')
            
        Returns:
            Aggregated confidence score
        """
        if not confidence_list:
            return 0.5  # Default confidence if none provided
        
        if method == 'average':
            return sum(confidence_list) / len(confidence_list)
        elif method == 'min':
            return min(confidence_list)
        elif method == 'max':
            return max(confidence_list)
        elif method == 'weighted':
            # Weight earlier steps more heavily (they are more fundamental)
            weights = [1.0 / (i + 1) for i in range(len(confidence_list))]
            weighted_sum = sum(c * w for c, w in zip(confidence_list, weights))
            weight_sum = sum(weights)
            return weighted_sum / weight_sum
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def confidence_to_uncertainty(self, confidence_score: float) -> float:
        """
        Convert confidence score to uncertainty/wrongness contribution
        
        Args:
            confidence_score: Model confidence (0.0 to 1.0)
            
        Returns:
            Uncertainty contribution (higher for lower confidence)
        """
        # If confidence is high, uncertainty is low
        # If confidence is low, uncertainty is high
        return 1.0 - confidence_score
    
    def evaluate_confidence_based_wrongness(self, 
                                          cot_text: str, 
                                          confidence_data: Optional[Dict] = None) -> float:
        """
        Evaluate wrongness contribution based on model confidence
        
        Args:
            cot_text: The Chain of Thought text
            confidence_data: Optional dictionary containing confidence information
                           Expected keys: 'step_confidences', 'overall_confidence', etc.
            
        Returns:
            Wrongness contribution from confidence (0.0 to 1.0)
        """
        if confidence_data is None:
            # If no confidence data is provided, return neutral contribution
            return 0.5  # Neutral uncertainty when confidence is unknown
        
        # Extract various confidence measures
        step_confidences = confidence_data.get('step_confidences', [])
        overall_confidence = confidence_data.get('overall_confidence', None)
        
        if step_confidences:
            # Process step-by-step confidences
            aggregated_conf = self.process_confidence_scores(step_confidences, method='min')
            return self.confidence_to_uncertainty(aggregated_conf)
        elif overall_confidence is not None:
            # Use overall confidence if available
            return self.confidence_to_uncertainty(overall_confidence)
        else:
            # If no confidence data is usable, return neutral
            return 0.5


def integrate_confidence_in_verifier(verifier_result: Dict, 
                                   confidence_data: Optional[Dict] = None,
                                   confidence_weight: float = 0.2) -> Dict:
    """
    Integrate model confidence into the final verifier result
    
    Args:
        verifier_result: Result from the main verifier
        confidence_data: Optional confidence information 
        confidence_weight: Weight to give to confidence in the final score
        
    Returns:
        Updated result dictionary with confidence integration
    """
    if confidence_data is None:
        # If no confidence data, return original result unchanged
        return verifier_result
    
    evaluator = ModelConfidenceEvaluator()
    
    # Calculate confidence-based wrongness
    confidence_wrongness = evaluator.evaluate_confidence_based_wrongness(
        verifier_result.get('predicted_cot', ''), 
        confidence_data
    )
    
    # Adjust the final wrongness score based on confidence
    original_wrongness = verifier_result['wrongness_score']
    
    # Weighted combination: original components and confidence
    # For now, we adjust the overall score by incorporating confidence
    adjusted_wrongness = (
        (1 - confidence_weight) * original_wrongness + 
        confidence_weight * confidence_wrongness
    )
    
    # Update the result
    updated_result = verifier_result.copy()
    updated_result['wrongness_score'] = min(1.0, max(0.0, adjusted_wrongness))
    updated_result['confidence_wrongness_contribution'] = confidence_wrongness
    updated_result['confidence_weight'] = confidence_weight
    updated_result['confidence_data_used'] = True
    
    return updated_result
