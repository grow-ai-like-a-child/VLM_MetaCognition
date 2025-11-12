"""
Data preprocessing module for model fitting.

This module converts CSV data to dataCounts format used for model fitting.
"""

import pandas as pd
import numpy as np
from scipy.stats import norm
from pathlib import Path
from typing import Dict, Tuple, List


def compute_sdt_criteria(stimulus: np.ndarray, response: np.ndarray, 
                        confidence: np.ndarray, nratings: int) -> np.ndarray:
    """
    Compute SDT criteria from stimulus, response, and confidence data.
    
    This is the Python equivalent of MATLAB's computeSDTcriteria function.
    It computes all criterion locations according to standard SDT with 
    equal variance assumption.
    
    Parameters:
    -----------
    stimulus : np.ndarray
        Stimulus values (0 for S1, 1 for S2)
    response : np.ndarray
        Response values (0 for S1, 1 for S2)
    confidence : np.ndarray
        Confidence ratings (1 to nratings)
    nratings : int
        Number of confidence ratings
        
    Returns:
    --------
    np.ndarray
        Criteria values (2*nratings-1 elements)
    """
    # Convert to MATLAB-style indexing (1 for S1, 2 for S2)
    # In MATLAB: min(stimulus) is S1 (noise), max(stimulus) is S2 (signal)
    # In Python: 0 is S1, 1 is S2, so we convert: 0->1, 1->2
    stim_matlab = stimulus + 1  # 0->1, 1->2
    resp_matlab = response + 1   # 0->1, 1->2
    
    # Initialize HR and FAR arrays
    n_criteria = 2 * nratings - 1
    HR = np.zeros(n_criteria)
    FAR = np.zeros(n_criteria)
    
    # Count trials
    n_s2 = np.sum(stim_matlab == 2)  # Signal trials
    n_s1 = np.sum(stim_matlab == 1)   # Noise trials
    
    # Confidence criteria on the left of the decision criterion
    for roc_point in range(1, nratings):
        idx = roc_point - 1
        # HR: signal trials with (S2 response OR confidence <= nratings-roc_point)
        HR[idx] = np.sum((stim_matlab == 2) & 
                        ((resp_matlab == 2) | (confidence <= nratings - roc_point))) / n_s2 if n_s2 > 0 else 0.5
        # FAR: noise trials with (S2 response OR confidence <= nratings-roc_point)
        FAR[idx] = np.sum((stim_matlab == 1) & 
                         ((resp_matlab == 2) | (confidence <= nratings - roc_point))) / n_s1 if n_s1 > 0 else 0.5
    
    # Decision criterion and confidence criteria to the right of it
    for roc_point in range(nratings, 2 * nratings):
        idx = roc_point - 1
        # HR: signal trials with S2 response AND confidence > roc_point-nratings
        HR[idx] = np.sum((stim_matlab == 2) & (resp_matlab == 2) & 
                        (confidence > roc_point - nratings)) / n_s2 if n_s2 > 0 else 0.5
        # FAR: noise trials with S2 response AND confidence > roc_point-nratings
        FAR[idx] = np.sum((stim_matlab == 1) & (resp_matlab == 2) & 
                         (confidence > roc_point - nratings)) / n_s1 if n_s1 > 0 else 0.5
    
    # Correct for values of 0 or 1 (log-linear correction)
    HR[HR == 0] = 0.5 / n_s2 if n_s2 > 0 else 0.5
    HR[HR == 1] = 1 - 0.5 / n_s2 if n_s2 > 0 else 0.5
    FAR[FAR == 0] = 0.5 / n_s1 if n_s1 > 0 else 0.5
    FAR[FAR == 1] = 1 - 0.5 / n_s1 if n_s1 > 0 else 0.5
    
    # Compute criteria: c = -0.5 * (norminv(HR) + norminv(FAR))
    criteria = -0.5 * (norm.ppf(HR) + norm.ppf(FAR))
    
    # Clip to reasonable range (same as MATLAB)
    criteria = np.clip(criteria, -20.0, 20.0)
    
    return criteria


def load_data(csv_file: str) -> pd.DataFrame:
    """
    Load CSV data file.
    
    Parameters:
    -----------
    csv_file : str
        Path to CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded data
    """
    return pd.read_csv(csv_file)


def convert_to_dataCounts(df: pd.DataFrame, nratings: int = 5) -> Tuple[Dict, Dict, int, int]:
    """
    Convert CSV data to dataCounts format.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input data with columns: stimulus_type, difficulty_level, choice, confidence, model, task
    nratings : int
        Number of confidence ratings (default: 5)
        
    Returns:
    --------
    dataCounts : dict
        Dictionary with keys (subject, condition) -> 2x10 numpy array
    exptData : dict
        Dictionary with experimental data (dprime, c, accuracy, meanConf, criteria)
    nSubjects : int
        Number of subjects (model-task combinations)
    nConditions : int
        Number of conditions (difficulty levels)
    """
    # Create subject identifier (model-task combination)
    df['subject_id'] = df['model'] + '_' + df['task']
    unique_subjects = df['subject_id'].unique()
    nSubjects = len(unique_subjects)
    
    # Create subject index mapping
    subject_map = {subj: idx + 1 for idx, subj in enumerate(sorted(unique_subjects))}
    df['subject_idx'] = df['subject_id'].map(subject_map)
    
    # Get unique difficulty levels (conditions)
    unique_difficulties = sorted(df['difficulty_level'].unique())
    nConditions = len(unique_difficulties)
    
    # Convert stimulus and response to numeric (0-based: S1=0, S2=1)
    df['stim'] = (df['stimulus_type'] == 'S2').astype(int)
    df['resp'] = (df['choice'] == 'S2').astype(int)
    
    # Map difficulty_level to condition index (1-based)
    difficulty_map = {diff: idx + 1 for idx, diff in enumerate(unique_difficulties)}
    df['condition'] = df['difficulty_level'].map(difficulty_map)
    
    # Initialize dataCounts and exptData
    dataCounts = {}
    exptData = {
        'dprime': np.zeros((nSubjects, nConditions)),
        'c': np.zeros((nSubjects, nConditions)),
        'accuracy': np.zeros((nSubjects, nConditions)),
        'meanConf': np.zeros((nSubjects, nConditions)),
        'criteria': np.zeros((nSubjects, 2 * nratings - 1))
    }
    
    # Process each subject
    for subject_idx in range(1, nSubjects + 1):
        subject_data = df[df['subject_idx'] == subject_idx].copy()
        
        if len(subject_data) == 0:
            continue
            
        # Get subject info
        subject_model = subject_data['model'].iloc[0]
        subject_task = subject_data['task'].iloc[0]
        
        # Process each condition
        for condition_idx in range(1, nConditions + 1):
            condition_data = subject_data[subject_data['condition'] == condition_idx].copy()
            
            if len(condition_data) == 0:
                continue
            
            # Initialize counts matrix: 2 (stimuli) x 10 (2*nratings)
            counts_matrix = np.zeros((2, 2 * nratings))
            
            # Count trials for each stimulus-response-confidence combination
            for stimulus in [0, 1]:  # S1=0, S2=1
                for response in [0, 1]:  # S1=0, S2=1
                    for confidence in range(1, nratings + 1):
                        mask = (
                            (condition_data['stim'] == stimulus) &
                            (condition_data['resp'] == response) &
                            (condition_data['confidence'] == confidence)
                        )
                        count = mask.sum()
                        
                        # Column indexing (same as MATLAB code)
                        # MATLAB uses 1-based indexing, Python uses 0-based
                        if response == 0:  # S1 response
                            # Column is nratings+1-confidence
                            # confidence=1 -> col=5 (index 4), confidence=5 -> col=1 (index 0)
                            col_idx = nratings + 1 - confidence - 1  # -1 for 0-based indexing
                        else:  # S2 response
                            # Column is confidence+nratings
                            # confidence=1 -> col=6 (index 5), confidence=5 -> col=10 (index 9)
                            col_idx = confidence + nratings - 1  # -1 for 0-based indexing
                        
                        # Ensure valid index
                        if 0 <= col_idx < 2 * nratings:
                            counts_matrix[stimulus, col_idx] = count
            
            dataCounts[(subject_idx, condition_idx)] = counts_matrix
            
            # Calculate exptData for this condition
            # Accuracy
            correct = (condition_data['stim'] == condition_data['resp'])
            exptData['accuracy'][subject_idx - 1, condition_idx - 1] = correct.mean()
            
            # Mean confidence
            exptData['meanConf'][subject_idx - 1, condition_idx - 1] = condition_data['confidence'].mean()
            
            # dprime and c
            stim = condition_data['stim'].values
            resp = condition_data['resp'].values
            
            # Calculate hit rate and false alarm rate
            # S2 response is considered "Yes"
            hit_rate = ((stim == 1) & (resp == 1)).sum() / (stim == 1).sum() if (stim == 1).sum() > 0 else 0.5
            fa_rate = ((stim == 0) & (resp == 1)).sum() / (stim == 0).sum() if (stim == 0).sum() > 0 else 0.5
            
            # Avoid 0 and 1 (log-linear correction)
            hit_rate = max(0.01, min(0.99, hit_rate))
            fa_rate = max(0.01, min(0.99, fa_rate))
            
            # Calculate dprime and c
            exptData['dprime'][subject_idx - 1, condition_idx - 1] = norm.ppf(hit_rate) - norm.ppf(fa_rate)
            exptData['c'][subject_idx - 1, condition_idx - 1] = -0.5 * (norm.ppf(hit_rate) + norm.ppf(fa_rate))
        
        # Calculate criteria (using all conditions for this subject)
        # This is critical for proper initial parameter estimation!
        subject_stim = subject_data['stim'].values
        subject_resp = subject_data['resp'].values
        subject_conf = subject_data['confidence'].values
        
        # Compute criteria using computeSDTcriteria (same as MATLAB)
        # This is essential for good initial parameters!
        criteria = compute_sdt_criteria(subject_stim, subject_resp, subject_conf, nratings)
        exptData['criteria'][subject_idx - 1, :] = criteria
    
    return dataCounts, exptData, nSubjects, nConditions


def get_subject_info(df: pd.DataFrame) -> Dict:
    """
    Get subject information mapping.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input data
        
    Returns:
    --------
    dict
        Dictionary mapping subject_idx to (model, task)
    """
    df['subject_id'] = df['model'] + '_' + df['task']
    unique_subjects = sorted(df['subject_id'].unique())
    subject_info = {}
    
    for idx, subj_id in enumerate(unique_subjects):
        subject_data = df[df['subject_id'] == subj_id].iloc[0]
        subject_info[idx + 1] = {
            'model': subject_data['model'],
            'task': subject_data['task'],
            'subject_id': subj_id
        }
    
    return subject_info

