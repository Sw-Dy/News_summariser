"""
Evaluation metrics for text summarization
"""

import numpy as np
from typing import Dict, List, Optional, Union
import logging
import torch
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize, sent_tokenize

# Download NLTK resources
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

logger = logging.getLogger(__name__)


class SummarizationEvaluator:
    """
    Evaluator for text summarization models
    """
    
    def __init__(
        self,
        metrics: List[str] = ["rouge", "bleu", "bertscore", "length", "novelty"],
        rouge_types: List[str] = ["rouge1", "rouge2", "rougeL"],
        use_stemmer: bool = True,
        bert_score_model: str = "microsoft/deberta-xlarge-mnli",
        bert_score_batch_size: int = 8,
        device: Optional[torch.device] = None
    ):
        """
        Initialize summarization evaluator
        
        Args:
            metrics: List of metrics to compute
            rouge_types: List of ROUGE metrics to compute
            use_stemmer: Whether to use stemming for ROUGE
            bert_score_model: Model to use for BERTScore
            bert_score_batch_size: Batch size for BERTScore
            device: Device to use
        """
        self.metrics = metrics
        self.rouge_types = rouge_types
        self.use_stemmer = use_stemmer
        self.bert_score_model = bert_score_model
        self.bert_score_batch_size = bert_score_batch_size
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Initialize ROUGE scorer
        if "rouge" in metrics:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                rouge_types=rouge_types,
                use_stemmer=use_stemmer
            )
        
        # Initialize BLEU smoother
        if "bleu" in metrics:
            self.bleu_smoother = SmoothingFunction().method1
    
    def compute_rouge(self, references: List[str], predictions: List[str]) -> Dict[str, float]:
        """
        Compute ROUGE scores
        
        Args:
            references: List of reference summaries
            predictions: List of predicted summaries
            
        Returns:
            Dictionary of ROUGE scores
        """
        scores = {rouge_type: [] for rouge_type in self.rouge_types}
        
        for reference, prediction in zip(references, predictions):
            # Skip empty predictions
            if not prediction.strip():
                continue
            
            # Compute ROUGE scores
            rouge_scores = self.rouge_scorer.score(reference, prediction)
            
            # Add scores
            for rouge_type in self.rouge_types:
                scores[rouge_type].append(rouge_scores[rouge_type].fmeasure)
        
        # Compute average scores
        avg_scores = {
            f"{rouge_type}": np.mean(score_list) if score_list else 0.0
            for rouge_type, score_list in scores.items()
        }
        
        return avg_scores
    
    def compute_bleu(self, references: List[str], predictions: List[str]) -> Dict[str, float]:
        """
        Compute BLEU scores
        
        Args:
            references: List of reference summaries
            predictions: List of predicted summaries
            
        Returns:
            Dictionary of BLEU scores
        """
        bleu_1_scores = []
        bleu_2_scores = []
        bleu_3_scores = []
        bleu_4_scores = []
        
        for reference, prediction in zip(references, predictions):
            # Skip empty predictions
            if not prediction.strip():
                continue
            
            # Tokenize reference and prediction
            reference_tokens = word_tokenize(reference.lower())
            prediction_tokens = word_tokenize(prediction.lower())
            
            # Skip if reference or prediction is empty
            if not reference_tokens or not prediction_tokens:
                continue
            
            # Compute BLEU scores
            try:
                bleu_1 = sentence_bleu([reference_tokens], prediction_tokens, 
                                       weights=(1, 0, 0, 0), smoothing_function=self.bleu_smoother)
                bleu_2 = sentence_bleu([reference_tokens], prediction_tokens, 
                                       weights=(0.5, 0.5, 0, 0), smoothing_function=self.bleu_smoother)
                bleu_3 = sentence_bleu([reference_tokens], prediction_tokens, 
                                       weights=(0.33, 0.33, 0.33, 0), smoothing_function=self.bleu_smoother)
                bleu_4 = sentence_bleu([reference_tokens], prediction_tokens, 
                                       weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=self.bleu_smoother)
                
                # Add scores
                bleu_1_scores.append(bleu_1)
                bleu_2_scores.append(bleu_2)
                bleu_3_scores.append(bleu_3)
                bleu_4_scores.append(bleu_4)
            except Exception as e:
                logger.warning(f"Error computing BLEU score: {e}")
        
        # Compute average scores
        avg_scores = {
            "bleu_1": np.mean(bleu_1_scores) if bleu_1_scores else 0.0,
            "bleu_2": np.mean(bleu_2_scores) if bleu_2_scores else 0.0,
            "bleu_3": np.mean(bleu_3_scores) if bleu_3_scores else 0.0,
            "bleu_4": np.mean(bleu_4_scores) if bleu_4_scores else 0.0
        }
        
        return avg_scores
    
    def compute_bert_score(self, references: List[str], predictions: List[str]) -> Dict[str, float]:
        """
        Compute BERTScore
        
        Args:
            references: List of reference summaries
            predictions: List of predicted summaries
            
        Returns:
            Dictionary of BERTScore scores
        """
        # Skip empty predictions
        valid_pairs = [(ref, pred) for ref, pred in zip(references, predictions) if pred.strip()]
        
        if not valid_pairs:
            return {"bert_score_precision": 0.0, "bert_score_recall": 0.0, "bert_score_f1": 0.0}
        
        valid_refs, valid_preds = zip(*valid_pairs)
        
        # Compute BERTScore
        try:
            P, R, F1 = bert_score(
                valid_preds,
                valid_refs,
                model_type=self.bert_score_model,
                batch_size=self.bert_score_batch_size,
                device=self.device
            )
            
            # Compute average scores
            avg_scores = {
                "bert_score_precision": P.mean().item(),
                "bert_score_recall": R.mean().item(),
                "bert_score_f1": F1.mean().item()
            }
        except Exception as e:
            logger.warning(f"Error computing BERTScore: {e}")
            avg_scores = {
                "bert_score_precision": 0.0,
                "bert_score_recall": 0.0,
                "bert_score_f1": 0.0
            }
        
        return avg_scores
    
    def compute_length_statistics(self, references: List[str], predictions: List[str]) -> Dict[str, float]:
        """
        Compute length statistics
        
        Args:
            references: List of reference summaries
            predictions: List of predicted summaries
            
        Returns:
            Dictionary of length statistics
        """
        reference_lengths = []
        prediction_lengths = []
        length_ratios = []
        
        for reference, prediction in zip(references, predictions):
            # Skip empty predictions
            if not prediction.strip():
                continue
            
            # Compute lengths
            reference_length = len(word_tokenize(reference))
            prediction_length = len(word_tokenize(prediction))
            
            # Add lengths
            reference_lengths.append(reference_length)
            prediction_lengths.append(prediction_length)
            
            # Compute length ratio
            if reference_length > 0:
                length_ratios.append(prediction_length / reference_length)
        
        # Compute average statistics
        avg_stats = {
            "reference_length": np.mean(reference_lengths) if reference_lengths else 0.0,
            "prediction_length": np.mean(prediction_lengths) if prediction_lengths else 0.0,
            "length_ratio": np.mean(length_ratios) if length_ratios else 0.0
        }
        
        return avg_stats
    
    def compute_novelty(self, sources: List[str], predictions: List[str]) -> Dict[str, float]:
        """
        Compute novelty scores (percentage of n-grams in prediction not in source)
        
        Args:
            sources: List of source documents
            predictions: List of predicted summaries
            
        Returns:
            Dictionary of novelty scores
        """
        unigram_novelty = []
        bigram_novelty = []
        trigram_novelty = []
        
        for source, prediction in zip(sources, predictions):
            # Skip empty predictions
            if not prediction.strip():
                continue
            
            # Tokenize source and prediction
            source_tokens = word_tokenize(source.lower())
            prediction_tokens = word_tokenize(prediction.lower())
            
            # Skip if source or prediction is empty
            if not source_tokens or not prediction_tokens:
                continue
            
            # Extract n-grams from source
            source_unigrams = set(source_tokens)
            source_bigrams = set(zip(source_tokens[:-1], source_tokens[1:]))
            source_trigrams = set(zip(source_tokens[:-2], source_tokens[1:-1], source_tokens[2:]))
            
            # Extract n-grams from prediction
            prediction_unigrams = set(prediction_tokens)
            prediction_bigrams = set(zip(prediction_tokens[:-1], prediction_tokens[1:]))
            prediction_trigrams = set(zip(prediction_tokens[:-2], prediction_tokens[1:-1], prediction_tokens[2:]))
            
            # Compute novelty
            if prediction_unigrams:
                unigram_novelty.append(len(prediction_unigrams - source_unigrams) / len(prediction_unigrams))
            
            if prediction_bigrams:
                bigram_novelty.append(len(prediction_bigrams - source_bigrams) / len(prediction_bigrams))
            
            if prediction_trigrams:
                trigram_novelty.append(len(prediction_trigrams - source_trigrams) / len(prediction_trigrams))
        
        # Compute average novelty
        avg_novelty = {
            "unigram_novelty": np.mean(unigram_novelty) if unigram_novelty else 0.0,
            "bigram_novelty": np.mean(bigram_novelty) if bigram_novelty else 0.0,
            "trigram_novelty": np.mean(trigram_novelty) if trigram_novelty else 0.0
        }
        
        return avg_novelty
    
    def compute_extractive_fragments(self, sources: List[str], predictions: List[str]) -> Dict[str, float]:
        """
        Compute extractive fragment statistics
        
        Args:
            sources: List of source documents
            predictions: List of predicted summaries
            
        Returns:
            Dictionary of extractive fragment statistics
        """
        fragment_coverage = []
        fragment_density = []
        
        for source, prediction in zip(sources, predictions):
            # Skip empty predictions
            if not prediction.strip():
                continue
            
            # Tokenize source and prediction
            source_tokens = word_tokenize(source.lower())
            prediction_tokens = word_tokenize(prediction.lower())
            
            # Skip if source or prediction is empty
            if not source_tokens or not prediction_tokens:
                continue
            
            # Find extractive fragments
            fragments = []
            i = 0
            
            while i < len(prediction_tokens):
                # Find longest matching fragment
                longest_fragment = []
                
                for j in range(len(source_tokens)):
                    # Check for matching fragment
                    fragment = []
                    
                    for k in range(min(len(prediction_tokens) - i, len(source_tokens) - j)):
                        if prediction_tokens[i + k] == source_tokens[j + k]:
                            fragment.append(prediction_tokens[i + k])
                        else:
                            break
                    
                    # Update longest fragment
                    if len(fragment) > len(longest_fragment):
                        longest_fragment = fragment
                
                # Add fragment if it's longer than 1 token
                if len(longest_fragment) > 1:
                    fragments.append(longest_fragment)
                    i += len(longest_fragment)
                else:
                    i += 1
            
            # Compute fragment coverage and density
            if prediction_tokens:
                coverage = sum(len(fragment) for fragment in fragments) / len(prediction_tokens)
                density = sum(len(fragment) ** 2 for fragment in fragments) / len(prediction_tokens)
                
                fragment_coverage.append(coverage)
                fragment_density.append(density)
        
        # Compute average statistics
        avg_stats = {
            "fragment_coverage": np.mean(fragment_coverage) if fragment_coverage else 0.0,
            "fragment_density": np.mean(fragment_density) if fragment_density else 0.0
        }
        
        return avg_stats
    
    def evaluate(
        self,
        sources: List[str],
        references: List[str],
        predictions: List[str]
    ) -> Dict[str, float]:
        """
        Evaluate predictions
        
        Args:
            sources: List of source documents
            references: List of reference summaries
            predictions: List of predicted summaries
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Initialize results
        results = {}
        
        # Compute ROUGE scores
        if "rouge" in self.metrics:
            rouge_scores = self.compute_rouge(references, predictions)
            results.update(rouge_scores)
        
        # Compute BLEU scores
        if "bleu" in self.metrics:
            bleu_scores = self.compute_bleu(references, predictions)
            results.update(bleu_scores)
        
        # Compute BERTScore
        if "bertscore" in self.metrics:
            bert_scores = self.compute_bert_score(references, predictions)
            results.update(bert_scores)
        
        # Compute length statistics
        if "length" in self.metrics:
            length_stats = self.compute_length_statistics(references, predictions)
            results.update(length_stats)
        
        # Compute novelty
        if "novelty" in self.metrics:
            novelty_scores = self.compute_novelty(sources, predictions)
            results.update(novelty_scores)
        
        # Compute extractive fragments
        if "extractive" in self.metrics:
            extractive_stats = self.compute_extractive_fragments(sources, predictions)
            results.update(extractive_stats)
        
        return results