#!/usr/bin/env python3
"""
Run evaluation of the candidate's solution using example questions.
"""
import sys
import os

from evaluator import Evaluator, load_example_qa
from candidate_solution import answer

def main():
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    data_file = os.path.join(data_dir, 'enwiki', 'enwiki-1gb.xml')
    
    if not os.path.exists(data_file):
        print(f"Error: Wikipedia XML file not found at {data_file}")
        print("Please ensure the data file exists.")
        sys.exit(1)
    
    # Load example Q&A
    example_qa_path = os.path.join(data_dir, 'example_qa.json')
    qa_set = load_example_qa(example_qa_path)
    
    # Run evaluation with defaults
    evaluator = Evaluator(qa_set, verbose=True)
    evaluator.run_evaluation(answer, data_file, max_workers=5)

if __name__ == "__main__":
    main()