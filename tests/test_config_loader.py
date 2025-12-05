"""
Tests for configuration loader.
"""

import pytest
import os
import tempfile
import yaml
import copy
from src.config_loader import ConfigLoader


class TestConfigLoader:
    """Test suite for ConfigLoader class."""
    
    @pytest.fixture(autouse=True)
    def reset_default_config(self):
        """Reset DEFAULT_CONFIG before each test to prevent pollution."""
        # Store original
        original = copy.deepcopy(ConfigLoader.DEFAULT_CONFIG)
        yield
        # Restore after test
        ConfigLoader.DEFAULT_CONFIG = original
    
    def test_load_default_config(self):
        """Test loading default configuration file."""
        config_loader = ConfigLoader()
        assert config_loader.config is not None
        assert isinstance(config_loader.config, dict)
    
    def test_get_simple_key(self):
        """Test getting simple configuration key."""
        config_loader = ConfigLoader()
        lowercase = config_loader.get('preprocessing.lowercase')
        assert lowercase is True
    
    def test_get_nested_key(self):
        """Test getting nested configuration key."""
        config_loader = ConfigLoader()
        alpha = config_loader.get('hybrid_weights.alpha')
        assert alpha == 0.4
    
    def test_get_nonexistent_key_with_default(self):
        """Test getting nonexistent key returns default."""
        config_loader = ConfigLoader()
        value = config_loader.get('nonexistent.key', default='default_value')
        assert value == 'default_value'
    
    def test_get_section(self):
        """Test getting entire configuration section."""
        config_loader = ConfigLoader()
        preprocessing = config_loader.get_section('preprocessing')
        assert isinstance(preprocessing, dict)
        assert 'lowercase' in preprocessing
        assert 'remove_stopwords' in preprocessing
    
    def test_update_config(self):
        """Test updating configuration value."""
        config_loader = ConfigLoader()
        config_loader.update('retrieval.top_k', 20)
        assert config_loader.get('retrieval.top_k') == 20
    
    def test_save_config(self):
        """Test saving configuration to file."""
        config_loader = ConfigLoader()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            temp_path = f.name
        
        try:
            config_loader.save(temp_path)
            assert os.path.exists(temp_path)
            
            # Verify saved content
            with open(temp_path, 'r') as f:
                saved_config = yaml.safe_load(f)
            assert saved_config == config_loader.config
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    def test_validate_valid_config(self):
        """Test validation passes for valid configuration."""
        config_loader = ConfigLoader()
        # Should not raise any exception
        errors = config_loader.validate()
        assert errors == []
    
    def test_validate_invalid_bm25_k1(self):
        """Test validation fails for invalid BM25 k1 parameter."""
        config_dict = ConfigLoader.DEFAULT_CONFIG.copy()
        config_dict['indexing']['bm25_k1'] = -1.0  # Invalid: must be positive
        
        with pytest.raises(ValueError, match="Invalid value for 'indexing.bm25_k1'"):
            ConfigLoader.from_dict(config_dict, validate=True)
    
    def test_validate_invalid_bm25_b(self):
        """Test validation fails for invalid BM25 b parameter."""
        config_dict = ConfigLoader.DEFAULT_CONFIG.copy()
        config_dict['indexing']['bm25_b'] = 1.5  # Invalid: must be between 0 and 1
        
        with pytest.raises(ValueError, match="Invalid value for 'indexing.bm25_b'"):
            ConfigLoader.from_dict(config_dict, validate=True)
    
    def test_validate_invalid_strategy(self):
        """Test validation fails for invalid retrieval strategy."""
        config_dict = ConfigLoader.DEFAULT_CONFIG.copy()
        config_dict['retrieval']['default_strategy'] = 'invalid_strategy'
        
        with pytest.raises(ValueError, match="Invalid value for 'retrieval.default_strategy'"):
            ConfigLoader.from_dict(config_dict, validate=True)
    
    def test_validate_hybrid_weights_sum(self):
        """Test validation fails when hybrid weights don't sum to 1.0."""
        config_dict = ConfigLoader.DEFAULT_CONFIG.copy()
        config_dict['hybrid_weights'] = {'alpha': 0.5, 'beta': 0.5, 'gamma': 0.5}  # Sum = 1.5
        
        with pytest.raises(ValueError, match="Hybrid weights should sum to 1.0"):
            ConfigLoader.from_dict(config_dict, validate=True)
    
    def test_validate_rerank_top_n_constraint(self):
        """Test validation fails when rerank_top_n < top_k."""
        config_dict = ConfigLoader.DEFAULT_CONFIG.copy()
        config_dict['retrieval']['top_k'] = 20
        config_dict['retrieval']['rerank_top_n'] = 10  # Invalid: should be >= top_k
        
        with pytest.raises(ValueError, match="rerank_top_n.*should be >= top_k"):
            ConfigLoader.from_dict(config_dict, validate=True)
    
    def test_validate_missing_required_section(self):
        """Test validation fails when required section is missing."""
        config_dict = {'preprocessing': {}}  # Missing other required sections
        
        with pytest.raises(ValueError, match="Missing required section"):
            ConfigLoader.from_dict(config_dict, validate=True)
    
    def test_validate_invalid_ngram_range(self):
        """Test validation fails for invalid n-gram range."""
        config_dict = ConfigLoader.DEFAULT_CONFIG.copy()
        config_dict['preprocessing']['ngram_range'] = [3, 1]  # Invalid: start > end
        
        with pytest.raises(ValueError, match="Invalid value for 'preprocessing.ngram_range'"):
            ConfigLoader.from_dict(config_dict, validate=True)
    
    def test_merge_with_defaults(self):
        """Test merging partial config with defaults."""
        partial_config = {
            'preprocessing': {
                'lowercase': False
            },
            'retrieval': {
                'top_k': 15,
                'default_strategy': 'bm25',
                'rerank_top_n': 20
            },
            'indexing': {},
            'hybrid_weights': {
                'alpha': 0.4,
                'beta': 0.3,
                'gamma': 0.3
            }
        }
        
        config_loader = ConfigLoader.from_dict(partial_config, validate=False)
        config_loader.merge_with_defaults()
        
        # Check that partial values are preserved
        assert config_loader.get('preprocessing.lowercase') is False
        assert config_loader.get('retrieval.top_k') == 15
        
        # Check that missing values are filled with defaults
        assert config_loader.get('preprocessing.remove_stopwords') is True
        assert config_loader.get('indexing.bm25_k1') == 1.5
    
    def test_get_all(self):
        """Test getting entire configuration."""
        config_loader = ConfigLoader()
        all_config = config_loader.get_all()
        
        assert isinstance(all_config, dict)
        assert 'preprocessing' in all_config
        assert 'indexing' in all_config
        assert 'retrieval' in all_config
    
    def test_create_default(self):
        """Test creating ConfigLoader with default configuration."""
        config_loader = ConfigLoader.create_default()
        
        # Check that it has the expected structure
        assert 'preprocessing' in config_loader.config
        assert 'indexing' in config_loader.config
        assert 'retrieval' in config_loader.config
        assert 'hybrid_weights' in config_loader.config
        
        # Check specific default values
        assert config_loader.get('preprocessing.lowercase') is True
        assert config_loader.get('indexing.bm25_k1') == 1.5
        assert config_loader.get('retrieval.default_strategy') == 'hybrid'
    
    def test_from_dict(self):
        """Test creating ConfigLoader from dictionary."""
        config_dict = {
            'preprocessing': {'lowercase': True},
            'indexing': {'bm25_k1': 2.0},
            'retrieval': {'top_k': 5, 'default_strategy': 'bm25', 'rerank_top_n': 10},
            'hybrid_weights': {'alpha': 0.5, 'beta': 0.3, 'gamma': 0.2}
        }
        
        config_loader = ConfigLoader.from_dict(config_dict, validate=True)
        assert config_loader.get('indexing.bm25_k1') == 2.0
        assert config_loader.get('retrieval.top_k') == 5
    
    def test_validate_without_validation(self):
        """Test that validation can be skipped during initialization."""
        # Create invalid config but skip validation
        config_dict = {
            'preprocessing': {},
            'indexing': {'bm25_k1': -1.0},  # Invalid
            'retrieval': {'default_strategy': 'invalid', 'top_k': 10, 'rerank_top_n': 10},
            'hybrid_weights': {'alpha': 0.5, 'beta': 0.5, 'gamma': 0.5}  # Invalid sum
        }
        
        # Should not raise when validate=False
        config_loader = ConfigLoader.from_dict(config_dict, validate=False)
        assert config_loader.get('indexing.bm25_k1') == -1.0
        
        # Should raise when explicitly calling validate()
        with pytest.raises(ValueError):
            config_loader.validate()
