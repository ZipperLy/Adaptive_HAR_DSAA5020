"""Restore ignored search JSON files from lossless Git records; no inference."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from adaptivehar_part3.repository_support import prepare_repository_records
if __name__=='__main__':
    prepare_repository_records()
    print('Lossless search records ready; frozen scientific content unchanged.')
