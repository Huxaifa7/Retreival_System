@echo off
echo Running query processor tests...
python -m pytest tests/test_query_processor.py -v --tb=short -x
echo Done.
