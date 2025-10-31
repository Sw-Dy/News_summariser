"""
Module for improving factuality and reducing hallucinations in generated summaries
"""

import re
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Union
from transformers import AutoModelForSequenceClassification, AutoTokenizer

class EntityExtractor:
    """
    Extract named entities from text using regex patterns
    """
    def __init__(self):
        # Simple regex patterns for entity extraction
        self.patterns = {
            'dates': r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?),?\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b',
            'numbers': r'\b\d+(?:,\d+)*(?:\.\d+)?\s*(?:percent|%|million|billion|trillion|thousand|hundred|dozen)?\b',
            'proper_nouns': r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b',
            'quotes': r'"([^"]*)"|\u201c([^\u201d]*)\u201d'
        }
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract entities from text
        
        Args:
            text: Input text
            
        Returns:
            Dictionary of entity types and their occurrences
        """
        entities = {}
        for entity_type, pattern in self.patterns.items():
            matches = re.findall(pattern, text)
            if entity_type == 'quotes':
                # Handle different quote formats
                extracted = []
                for match in matches:
                    if isinstance(match, tuple):
                        extracted.append(next(m for m in match if m))
                    else:
                        extracted.append(match)
                entities[entity_type] = extracted
            else:
                entities[entity_type] = matches
        return entities


class FactualityChecker:
    """
    Check factuality of generated summaries using NLI models
    """
    def __init__(self, model_name: str = "facebook/bart-large-mnli", device: str = None):
        """
        Initialize factuality checker
        
        Args:
            model_name: NLI model name
            device: Device to run the model on
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.id2label = {0: 'contradiction', 1: 'neutral', 2: 'entailment'}
    
    def check_factuality(self, source: str, summary: str, threshold: float = 0.5) -> Dict:
        """
        Check factuality of summary against source
        
        Args:
            source: Source document
            summary: Generated summary
            threshold: Threshold for contradiction detection
            
        Returns:
            Dictionary with factuality scores and contradictions
        """
        # Split summary into sentences
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', summary) if s.strip()]
        
        contradictions = []
        entailment_scores = []
        
        for sentence in sentences:
            # Skip very short sentences
            if len(sentence.split()) < 3:
                continue
                
            inputs = self.tokenizer(
                source, 
                sentence, 
                return_tensors="pt", 
                truncation=True, 
                max_length=512,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
            contradiction_score = probs[0, 0].item()
            entailment_score = probs[0, 2].item()
            
            entailment_scores.append(entailment_score)
            
            if contradiction_score > threshold:
                contradictions.append({
                    'sentence': sentence,
                    'contradiction_score': contradiction_score,
                    'entailment_score': entailment_score
                })
        
        return {
            'mean_entailment': np.mean(entailment_scores) if entailment_scores else 0.0,
            'contradictions': contradictions,
            'contradiction_count': len(contradictions),
            'factuality_score': 1.0 - (len(contradictions) / len(sentences) if sentences else 0)
        }


class EntityConsistencyChecker:
    """
    Check consistency of entities between source and summary
    """
    def __init__(self):
        """
        Initialize entity consistency checker
        """
        self.extractor = EntityExtractor()
    
    def check_consistency(self, source: str, summary: str) -> Dict:
        """
        Check consistency of entities between source and summary
        
        Args:
            source: Source document
            summary: Generated summary
            
        Returns:
            Dictionary with consistency scores and inconsistent entities
        """
        source_entities = self.extractor.extract_entities(source)
        summary_entities = self.extractor.extract_entities(summary)
        
        inconsistent_entities = {}
        entity_recall = {}
        
        for entity_type, entities in summary_entities.items():
            source_entity_set = set(source_entities.get(entity_type, []))
            inconsistent = [e for e in entities if e not in source_entity_set]
            
            if inconsistent:
                inconsistent_entities[entity_type] = inconsistent
            
            # Calculate recall
            if source_entity_set:
                entity_recall[entity_type] = len(set(entities) & source_entity_set) / len(source_entity_set)
            else:
                entity_recall[entity_type] = 1.0  # No entities to recall
        
        # Calculate overall consistency score
        total_entities = sum(len(entities) for entities in summary_entities.values())
        total_inconsistent = sum(len(entities) for entities in inconsistent_entities.values())
        
        consistency_score = 1.0 - (total_inconsistent / total_entities if total_entities else 0)
        
        return {
            'consistency_score': consistency_score,
            'inconsistent_entities': inconsistent_entities,
            'entity_recall': entity_recall
        }


class HallucinationReducer:
    """
    Reduce hallucinations in generated summaries
    """
    def __init__(
        self, 
        nli_model_name: str = "facebook/bart-large-mnli",
        device: str = None,
        contradiction_threshold: float = 0.5,
        consistency_threshold: float = 0.7
    ):
        """
        Initialize hallucination reducer
        
        Args:
            nli_model_name: NLI model name
            device: Device to run the model on
            contradiction_threshold: Threshold for contradiction detection
            consistency_threshold: Threshold for entity consistency
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.factuality_checker = FactualityChecker(nli_model_name, self.device)
        self.consistency_checker = EntityConsistencyChecker()
        self.contradiction_threshold = contradiction_threshold
        self.consistency_threshold = consistency_threshold
    
    def reduce_hallucinations(
        self, 
        source: str, 
        summaries: List[str],
        beam_scores: Optional[List[float]] = None
    ) -> Tuple[str, Dict]:
        """
        Reduce hallucinations in generated summaries
        
        Args:
            source: Source document
            summaries: List of candidate summaries
            beam_scores: List of beam scores for candidates
            
        Returns:
            Tuple of (best summary, metrics)
        """
        if not summaries:
            return "", {"error": "No summaries provided"}
        
        if len(summaries) == 1:
            # If only one summary, check and return it with metrics
            factuality = self.factuality_checker.check_factuality(
                source, summaries[0], self.contradiction_threshold
            )
            consistency = self.consistency_checker.check_consistency(source, summaries[0])
            
            return summaries[0], {
                "factuality": factuality,
                "consistency": consistency,
                "combined_score": (factuality['factuality_score'] + consistency['consistency_score']) / 2
            }
        
        # Normalize beam scores if provided
        if beam_scores:
            # Convert to numpy for easier manipulation
            beam_scores = np.array(beam_scores)
            # Min-max normalization to [0, 1]
            if np.max(beam_scores) != np.min(beam_scores):
                norm_beam_scores = (beam_scores - np.min(beam_scores)) / (np.max(beam_scores) - np.min(beam_scores))
            else:
                norm_beam_scores = np.ones_like(beam_scores)
        else:
            norm_beam_scores = np.ones(len(summaries))
        
        # Evaluate each summary
        candidates = []
        for i, summary in enumerate(summaries):
            factuality = self.factuality_checker.check_factuality(
                source, summary, self.contradiction_threshold
            )
            consistency = self.consistency_checker.check_consistency(source, summary)
            
            # Combine scores with beam score
            combined_score = (
                0.4 * factuality['factuality_score'] + 
                0.4 * consistency['consistency_score'] + 
                0.2 * norm_beam_scores[i]
            )
            
            candidates.append({
                "summary": summary,
                "factuality": factuality,
                "consistency": consistency,
                "beam_score": norm_beam_scores[i],
                "combined_score": combined_score
            })
        
        # Sort by combined score
        candidates.sort(key=lambda x: x["combined_score"], reverse=True)
        
        # Return the best candidate
        return candidates[0]["summary"], candidates[0]


class RAGSummarizer:
    """
    Retrieval-Augmented Generation for summarization
    """
    def __init__(
        self,
        retriever=None,
        summarizer=None,
        device: str = None
    ):
        """
        Initialize RAG summarizer
        
        Args:
            retriever: Document retriever
            summarizer: Summarization model
            device: Device to run the model on
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.retriever = retriever
        self.summarizer = summarizer
        
    def set_retriever(self, retriever):
        """Set document retriever"""
        self.retriever = retriever
        
    def set_summarizer(self, summarizer):
        """Set summarization model"""
        self.summarizer = summarizer
    
    def retrieve_relevant_passages(self, query: str, k: int = 3) -> List[str]:
        """
        Retrieve relevant passages for a query
        
        Args:
            query: Query text
            k: Number of passages to retrieve
            
        Returns:
            List of relevant passages
        """
        if not self.retriever:
            raise ValueError("Retriever not set")
        
        return self.retriever.retrieve(query, k)
    
    def summarize(
        self, 
        document: str, 
        use_retrieval: bool = True,
        num_beams: int = 4,
        max_length: int = 128
    ) -> Tuple[str, Dict]:
        """
        Generate summary with RAG
        
        Args:
            document: Document to summarize
            use_retrieval: Whether to use retrieval
            num_beams: Number of beams for generation
            max_length: Maximum summary length
            
        Returns:
            Tuple of (summary, metadata)
        """
        if not self.summarizer:
            raise ValueError("Summarizer not set")
        
        # Extract query from document (first sentence or title)
        query = document.split('.')[0] + '.'
        
        if use_retrieval and self.retriever:
            # Retrieve relevant passages
            passages = self.retrieve_relevant_passages(query)
            
            # Combine document with retrieved passages
            augmented_document = document + "\n\nAdditional context:\n" + "\n".join(passages)
            
            # Generate summary
            summary = self.summarizer.generate(
                augmented_document, 
                num_beams=num_beams,
                max_length=max_length
            )
            
            return summary, {
                "used_retrieval": True,
                "query": query,
                "num_passages": len(passages)
            }
        else:
            # Generate summary without retrieval
            summary = self.summarizer.generate(
                document,
                num_beams=num_beams,
                max_length=max_length
            )
            
            return summary, {
                "used_retrieval": False
            }