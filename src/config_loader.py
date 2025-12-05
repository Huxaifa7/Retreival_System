"""
Configuration loader for the Enhanced IR System.
"""

import os
import yaml
import copy
from typing import Dict, Any, List, Optional


class ConfigLoader:
    """Load and manage system configuration."""
    
    # Define default configuration structure and validation rules
    DEFAULT_CONFIG = {
        'preprocessing': {
            'lowercase': True,
            'remove_stopwords': True,
            'lemmatize': True,
            'extract_entities': True,
            'ngram_range': [1, 3],
            'stopwords_language': 'english'
        },
        'indexing': {
            'use_embeddings': True,
            'embedding_model': 'all-MiniLM-L6-v2',
            'bm25_k1': 1.5,
            'bm25_b': 0.75,
            'entity_boost_factor': 1.5
        },
        'retrieval': {
            'default_strategy': 'hybrid',
            'top_k': 10,
            'rerank_top_n': 20
        },
        'hybrid_weights': {
            'alpha': 0.4,
            'beta': 0.3,
            'gamma': 0.3
        },
        'evaluation': {
            'metrics': ['precision', 'recall', 'ndcg', 'map'],
            'k_values': [5, 10, 20]
        },
        'paths': {
            'raw_data': 'data/raw/',
            'processed_data': 'data/processed/',
            'indices': 'data/indices/',
            'models': 'models/',
            'results': 'data/results/'
        },
        'logging': {
            'level': 'INFO',
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        }
    }
    
    # Validation rules for configuration values
    VALIDATION_RULES = {
        'preprocessing.lowercase': lambda x: isinstance(x, bool),
        'preprocessing.remove_stopwords': lambda x: isinstance(x, bool),
        'preprocessing.lemmatize': lambda x: isinstance(x, bool),
        'preprocessing.extract_entities': lambda x: isinstance(x, bool),
        'preprocessing.ngram_range': lambda x: isinstance(x, list) and len(x) == 2 and all(isinstance(i, int) for i in x) and x[0] <= x[1],
        'preprocessing.stopwords_language': lambda x: isinstance(x, str),
        'indexing.use_embeddings': lambda x: isinstance(x, bool),
        'indexing.embedding_model': lambda x: isinstance(x, str),
        'indexing.bm25_k1': lambda x: isinstance(x, (int, float)) and x > 0,
        'indexing.bm25_b': lambda x: isinstance(x, (int, float)) and 0 <= x <= 1,
        'indexing.entity_boost_factor': lambda x: isinstance(x, (int, float)) and x >= 1.0,
        'retrieval.default_strategy': lambda x: isinstance(x, str) and x in ['boolean', 'tfidf', 'bm25', 'embedding', 'hybrid'],
        'retrieval.top_k': lambda x: isinstance(x, int) and x > 0,
        'retrieval.rerank_top_n': lambda x: isinstance(x, int) and x > 0,
        'hybrid_weights.alpha': lambda x: isinstance(x, (int, float)) and 0 <= x <= 1,
        'hybrid_weights.beta': lambda x: isinstance(x, (int, float)) and 0 <= x <= 1,
        'hybrid_weights.gamma': lambda x: isinstance(x, (int, float)) and 0 <= x <= 1,
        'evaluation.metrics': lambda x: isinstance(x, list) and all(isinstance(m, str) for m in x),
        'evaluation.k_values': lambda x: isinstance(x, list) and all(isinstance(k, int) and k > 0 for k in x),
        'logging.level': lambda x: isinstance(x, str) and x in ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
    }
    
    def __init__(self, config_path: str = None, validate: bool = True):
        """
        Initialize the configuration loader.
        
        Args:
            config_path: Path to configuration file. If None, uses default config.
            validate: Whether to validate configuration after loading.
        """
        if config_path is None:
            config_path = os.path.join("config", "default_config.yaml")
        
        self.config_path = config_path
        self.config = self._load_config()
        
        if validate:
            self.validate()
    
    def _load_config(self) -> Dict[str, Any]:
        """
        Load configuration from YAML file.
        
        Returns:
            Dictionary containing configuration parameters.
        """
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
        except yaml.YAMLError as e:
            raise ValueError(f"Error parsing configuration file: {e}")
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation, e.g., 'preprocessing.lowercase')
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section.
        
        Args:
            section: Section name (e.g., 'preprocessing', 'indexing')
            
        Returns:
            Dictionary containing section configuration
        """
        return self.config.get(section, {})
    
    def update(self, key: str, value: Any) -> None:
        """
        Update configuration value.
        
        Args:
            key: Configuration key (supports dot notation)
            value: New value
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, output_path: str = None) -> None:
        """
        Save configuration to file.
        
        Args:
            output_path: Path to save configuration. If None, overwrites original file.
        """
        if output_path is None:
            output_path = self.config_path
        
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, sort_keys=False)
    
    def validate(self) -> List[str]:
        """
        Validate configuration against validation rules.
        
        Returns:
            List of validation error messages. Empty list if valid.
            
        Raises:
            ValueError: If configuration is invalid and errors are found.
        """
        errors = []
        
        # Check for required sections
        required_sections = ['preprocessing', 'indexing', 'retrieval', 'hybrid_weights']
        for section in required_sections:
            if section not in self.config:
                errors.append(f"Missing required section: {section}")
        
        # Validate individual fields
        for key, validator in self.VALIDATION_RULES.items():
            value = self.get(key)
            if value is not None:
                try:
                    if not validator(value):
                        errors.append(f"Invalid value for '{key}': {value}")
                except Exception as e:
                    errors.append(f"Validation error for '{key}': {str(e)}")
        
        # Validate hybrid weights sum (should be close to 1.0)
        if 'hybrid_weights' in self.config:
            alpha = self.get('hybrid_weights.alpha', 0)
            beta = self.get('hybrid_weights.beta', 0)
            gamma = self.get('hybrid_weights.gamma', 0)
            weight_sum = alpha + beta + gamma
            if abs(weight_sum - 1.0) > 0.01:  # Allow small floating point errors
                errors.append(f"Hybrid weights should sum to 1.0, got {weight_sum}")
        
        # Validate rerank_top_n >= top_k
        top_k = self.get('retrieval.top_k')
        rerank_top_n = self.get('retrieval.rerank_top_n')
        if top_k is not None and rerank_top_n is not None:
            if rerank_top_n < top_k:
                errors.append(f"rerank_top_n ({rerank_top_n}) should be >= top_k ({top_k})")
        
        if errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            raise ValueError(error_msg)
        
        return errors
    
    def merge_with_defaults(self) -> None:
        """
        Merge current configuration with default values for missing keys.
        """
        def merge_dicts(base: Dict, overlay: Dict) -> Dict:
            """Recursively merge overlay into base."""
            result = copy.deepcopy(base)
            for key, value in overlay.items():
                if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                    result[key] = merge_dicts(result[key], value)
                else:
                    result[key] = copy.deepcopy(value)
            return result
        
        self.config = merge_dicts(self.DEFAULT_CONFIG, self.config)
    
    def get_all(self) -> Dict[str, Any]:
        """
        Get entire configuration dictionary.
        
        Returns:
            Complete configuration dictionary.
        """
        return self.config.copy()
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any], validate: bool = True) -> 'ConfigLoader':
        """
        Create ConfigLoader from dictionary.
        
        Args:
            config_dict: Configuration dictionary
            validate: Whether to validate configuration
            
        Returns:
            ConfigLoader instance
        """
        loader = cls.__new__(cls)
        loader.config_path = None
        loader.config = copy.deepcopy(config_dict)
        
        if validate:
            loader.validate()
        
        return loader
    
    @classmethod
    def create_default(cls) -> 'ConfigLoader':
        """
        Create ConfigLoader with default configuration.
        
        Returns:
            ConfigLoader instance with default configuration
        """
        return cls.from_dict(copy.deepcopy(cls.DEFAULT_CONFIG), validate=False)
