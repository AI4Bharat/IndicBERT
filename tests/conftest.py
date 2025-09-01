"""
Shared pytest fixtures and configuration for the test suite.
"""

import pytest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import MagicMock


@pytest.fixture
def temp_dir():
    """Create a temporary directory for tests."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_config():
    """Provide a sample configuration dictionary for testing."""
    return {
        "model_name": "test-model",
        "batch_size": 32,
        "learning_rate": 0.001,
        "epochs": 10,
        "max_length": 512,
    }


@pytest.fixture
def mock_transformers_model():
    """Mock a transformers model for testing."""
    mock_model = MagicMock()
    mock_model.eval.return_value = mock_model
    mock_model.train.return_value = mock_model
    return mock_model


@pytest.fixture
def mock_tokenizer():
    """Mock a tokenizer for testing."""
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode.return_value = [101, 102, 103]
    mock_tokenizer.decode.return_value = "test text"
    mock_tokenizer.vocab_size = 30000
    return mock_tokenizer


@pytest.fixture
def sample_text_data():
    """Provide sample text data for testing."""
    return [
        "This is a sample sentence in English.",
        "यह हिंदी में एक उदाहरण वाक्य है।",
        "এটি বাংলায় একটি নমুনা বাক্য।",
        "இது தமிழில் ஒரு மாதிரி வாக்கியம்।",
    ]


@pytest.fixture
def sample_dataset_dict():
    """Provide a sample dataset dictionary structure."""
    return {
        "train": {
            "text": ["Sample text 1", "Sample text 2"],
            "labels": [0, 1]
        },
        "validation": {
            "text": ["Validation text 1"],
            "labels": [0]
        },
        "test": {
            "text": ["Test text 1"],
            "labels": [1]
        }
    }


@pytest.fixture
def mock_file_path(temp_dir):
    """Create a mock file path for testing file operations."""
    file_path = temp_dir / "test_file.txt"
    file_path.write_text("Test content")
    return file_path


@pytest.fixture
def mock_model_config():
    """Provide mock model configuration."""
    return {
        "hidden_size": 768,
        "num_attention_heads": 12,
        "num_hidden_layers": 12,
        "vocab_size": 30000,
        "max_position_embeddings": 512,
    }


@pytest.fixture(autouse=True)
def reset_random_seeds():
    """Reset random seeds before each test for reproducibility."""
    import random
    import numpy as np
    
    random.seed(42)
    np.random.seed(42)
    
    # Try to set torch seed if torch is available
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(42)
            torch.cuda.manual_seed_all(42)
    except ImportError:
        pass


@pytest.fixture
def mock_training_args():
    """Provide mock training arguments."""
    return {
        "output_dir": "./results",
        "num_train_epochs": 3,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 64,
        "warmup_steps": 500,
        "weight_decay": 0.01,
        "logging_dir": "./logs",
    }