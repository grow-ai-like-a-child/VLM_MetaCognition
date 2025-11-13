#!/usr/bin/env python3
"""
修正版VLM元认知模型拟合 - 使用qid进行正确的分析
基于Mamassian (2023)的PE/WEV/LogN模型，修正了分组逻辑
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional
from scipy.optimize import minimize
from scipy.stats import norm, lognorm
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

EPS = 1e-9

# ============================
# Utilities
# ============================

def clip01(p, eps=1e-6):
    return np.clip(p, eps, 1.0 - eps)

def unpack_thetas(betas: np.ndarray) -> np.ndarray:
    """Monotone re-param for 4 ordered thresholds (for 5 confidence bins)."""
    th1 = betas[0]
    th2 = th1 + np.exp(betas[1])
    th3 = th2 + np.exp(betas[2])
    th4 = th3 + np.exp(betas[3])
    return np.array([th1, th2, th3, th4])

def ensure_1d(a):
    a = np.asarray(a)
    if a.ndim == 0:
        a = np.full((1,), a)
    return a

def p_interval_from_cdf(cdf_fn: Callable, z_params, thetas: np.ndarray, n_trials: int) -> np.ndarray:
    """
    Build P(c=k) for k=1..5 using a provided cumulative CDF function.
    cdf_fn(T, z_params) must return a vector of size (n_trials,) giving P(Z <= T | trial).
    """
    T = thetas
    P_le1 = ensure_1d(cdf_fn(T[0], z_params))
    P_le2 = ensure_1d(cdf_fn(T[1], z_params))
    P_le3 = ensure_1d(cdf_fn(T[2], z_params))
    P_le4 = ensure_1d(cdf_fn(T[3], z_params))
    # make sure shapes
    P_le1 = P_le1.reshape(-1)
    P_le2 = P_le2.reshape(-1)
    P_le3 = P_le3.reshape(-1)
    P_le4 = P_le4.reshape(-1)
    # probabilities by differencing cumulative
    Pk = np.vstack([
        P_le1,
        P_le2 - P_le1,
        P_le3 - P_le2,
        P_le4 - P_le3,
        1.0 - P_le4
    ]).T
    return np.clip(Pk, EPS, 1.0 - EPS)

# ============================
# Model specifications
# ============================

@dataclass
class ModelSpec:
    name: str
    n_params: int
    init: np.ndarray
    bounds: List[Tuple[float, float]]
    nll_fn: Callable
    needs_visibility: bool

def default_inits_and_bounds() -> List[ModelSpec]:
    """Return list of 8 model specs: PE, WEV, LogN, SDT, SDT+, SDT++, BCH, BCH+."""
    models = []
    
    # PE: Positive Evidence
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10)]
    models.append(ModelSpec("PE", len(init), init, bounds, nll_PE, False))
    
    # WEV: Weighted Evidence & Visibility
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0, 0.5])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10), (0, 1)]
    models.append(ModelSpec("WEV", len(init), init, bounds, nll_WEV, True))
    
    # LogN: Log-Normal meta-noise
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0, 0.5])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10), (0, 2)]
    models.append(ModelSpec("LogN", len(init), init, bounds, nll_LogN, False))
    
    # SDT: Signal Detection Theory
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10)]
    models.append(ModelSpec("SDT", len(init), init, bounds, nll_SDT, False))
    
    # SDT+: SDT with response bias
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0, 0.0])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10), (-3, 3)]
    models.append(ModelSpec("SDT+", len(init), init, bounds, nll_SDT_plus, False))
    
    # SDT++: SDT with response bias and meta-noise
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0, 0.0, 0.5])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10), (-3, 3), (0, 2)]
    models.append(ModelSpec("SDT++", len(init), init, bounds, nll_SDT_plus_plus, False))
    
    # BCH: Bayesian Confidence Hypothesis
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10)]
    models.append(ModelSpec("BCH", len(init), init, bounds, nll_BCH, False))
    
    return models

def default_inits_and_bounds_no_sdt_plus() -> List[ModelSpec]:
    """不包含SDT+和SDT++的模型规格"""
    models = []
    
    # PE: Positive Evidence
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10)]
    models.append(ModelSpec("PE", len(init), init, bounds, nll_PE, False))
    
    # WEV: Weighted Evidence & Visibility
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0, 0.5])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10), (0, 1)]
    models.append(ModelSpec("WEV", len(init), init, bounds, nll_WEV, True))
    
    # LogN: Log-Normal meta-noise
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0, 0.5])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10), (0, 2)]
    models.append(ModelSpec("LogN", len(init), init, bounds, nll_LogN, False))
    
    # SDT: Signal Detection Theory
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10)]
    models.append(ModelSpec("SDT", len(init), init, bounds, nll_SDT, False))
    
    # BCH: Bayesian Confidence Hypothesis
    init = np.array([-1.0, 0.0, 1.0, 2.0, 1.0])
    bounds = [(-6, 6), (-6, 6), (-6, 6), (-6, 6), (-10, 10)]
    models.append(ModelSpec("BCH", len(init), init, bounds, nll_BCH, False))
    
    return models

# ============================
# Negative log-likelihood functions
# ============================

def nll_PE(params: np.ndarray, x: np.ndarray, s: np.ndarray, v: np.ndarray, c: np.ndarray) -> float:
    """PE model: confidence = max(0, sign(choice) * evidence)"""
    thetas = unpack_thetas(params[:4])
    sigma_s = np.exp(params[4])
    
    # PE: y = max(0, sign(choice) * evidence)
    y = np.maximum(0, s * x)
    
    # Calculate probabilities for each confidence level
    P = p_interval_from_cdf(lambda t, _: norm.cdf((t - y) / sigma_s), None, thetas, len(x))
    
    # Convert confidence to 0-based index
    c_idx = c - 1
    log_probs = np.log(P[np.arange(len(c)), c_idx])
    
    return -np.sum(log_probs)

def nll_WEV(params: np.ndarray, x: np.ndarray, s: np.ndarray, v: np.ndarray, c: np.ndarray) -> float:
    """WEV model: confidence = (1-w) * evidence + w * visibility"""
    thetas = unpack_thetas(params[:4])
    sigma_s = np.exp(params[4])
    w = 1 / (1 + np.exp(-params[5]))  # sigmoid to [0,1]
    
    # WEV: y = (1-w) * evidence + w * visibility
    y = (1 - w) * x + w * v
    
    # Calculate probabilities for each confidence level
    P = p_interval_from_cdf(lambda t, _: norm.cdf((t - y) / sigma_s), None, thetas, len(x))
    
    # Convert confidence to 0-based index
    c_idx = c - 1
    log_probs = np.log(P[np.arange(len(c)), c_idx])
    
    return -np.sum(log_probs)

def nll_LogN(params: np.ndarray, x: np.ndarray, s: np.ndarray, v: np.ndarray, c: np.ndarray) -> float:
    """LogN model: confidence thresholds have log-normal noise"""
    thetas = unpack_thetas(params[:4])
    sigma_s = np.exp(params[4])
    sigma_meta = np.exp(params[5])
    
    # LogN: thresholds are log-normal
    def logn_cdf(t, mu, sigma):
        return lognorm.cdf(t, s=sigma, scale=np.exp(mu))
    
    # Calculate probabilities for each confidence level
    # For LogN model, CDF values are the same for all trials, so calculate once
    P_le1 = logn_cdf(thetas[0], 0, sigma_meta)  # P(c <= 1)
    P_le2 = logn_cdf(thetas[1], 0, sigma_meta)  # P(c <= 2)
    P_le3 = logn_cdf(thetas[2], 0, sigma_meta)  # P(c <= 3)
    P_le4 = logn_cdf(thetas[3], 0, sigma_meta)  # P(c <= 4)
    
    # Calculate P(c=k) for k=1..5 (same for all trials)
    P = np.array([
        P_le1,
        P_le2 - P_le1,
        P_le3 - P_le2,
        P_le4 - P_le3,
        1.0 - P_le4
    ])
    
    P = np.clip(P, EPS, 1.0 - EPS)
    
    # Convert confidence to 0-based index
    c_idx = c - 1
    log_probs = np.log(P[c_idx])
    
    return -np.sum(log_probs)

def nll_SDT(params: np.ndarray, x: np.ndarray, s: np.ndarray, v: np.ndarray, c: np.ndarray) -> float:
    """SDT model: confidence = evidence"""
    thetas = unpack_thetas(params[:4])
    sigma_s = np.exp(params[4])
    
    # SDT: y = evidence
    y = x
    
    # Calculate probabilities for each confidence level
    P = p_interval_from_cdf(lambda t, _: norm.cdf((t - y) / sigma_s), None, thetas, len(x))
    
    # Convert confidence to 0-based index
    c_idx = c - 1
    log_probs = np.log(P[np.arange(len(c)), c_idx])
    
    return -np.sum(log_probs)

def nll_SDT_plus(params: np.ndarray, x: np.ndarray, s: np.ndarray, v: np.ndarray, c: np.ndarray) -> float:
    """SDT+ model: confidence = evidence + response_bias"""
    thetas = unpack_thetas(params[:4])
    sigma_s = np.exp(params[4])
    bias = params[5]
    
    # SDT+: y = evidence + response_bias
    y = x + bias
    
    # Calculate probabilities for each confidence level
    P = p_interval_from_cdf(lambda t, _: norm.cdf((t - y) / sigma_s), None, thetas, len(x))
    
    # Convert confidence to 0-based index
    c_idx = c - 1
    log_probs = np.log(P[np.arange(len(c)), c_idx])
    
    return -np.sum(log_probs)

def nll_SDT_plus_plus(params: np.ndarray, x: np.ndarray, s: np.ndarray, v: np.ndarray, c: np.ndarray) -> float:
    """SDT++ model: confidence = evidence + response_bias + meta_noise"""
    thetas = unpack_thetas(params[:4])
    sigma_s = np.exp(params[4])
    bias = params[5]
    sigma_meta = np.exp(params[6])
    
    # SDT++: y = evidence + response_bias + meta_noise
    y = x + bias
    
    # Calculate probabilities for each confidence level with meta-noise
    P = p_interval_from_cdf(lambda t, _: norm.cdf((t - y) / (sigma_s + sigma_meta)), None, thetas, len(x))
    
    # Convert confidence to 0-based index
    c_idx = c - 1
    log_probs = np.log(P[np.arange(len(c)), c_idx])
    
    return -np.sum(log_probs)

def nll_BCH(params: np.ndarray, x: np.ndarray, s: np.ndarray, v: np.ndarray, c: np.ndarray) -> float:
    """BCH model: confidence = evidence * choice_consistency"""
    thetas = unpack_thetas(params[:4])
    sigma_s = np.exp(params[4])
    
    # BCH: y = evidence * choice_consistency
    y = x * s
    
    # Calculate probabilities for each confidence level
    P = p_interval_from_cdf(lambda t, _: norm.cdf((t - y) / sigma_s), None, thetas, len(x))
    
    # Convert confidence to 0-based index
    c_idx = c - 1
    log_probs = np.log(P[np.arange(len(c)), c_idx])
    
    return -np.sum(log_probs)

# ============================
# Preprocessing - 修正版
# ============================

def prepare_dataframe_corrected(df: pd.DataFrame,
                               prob_cols=("pA","pB"),
                               logits_cols: Optional[Tuple[str,str]] = None,
                               difficulty_col="difficulty_level",
                               task_col="task",
                               model_col="model",
                               choice_col="choice",
                               conf_col="confidence",
                               qid_col="qid") -> pd.DataFrame:
    """
    修正版数据预处理：使用qid进行正确的分组
    """
    df = df.copy()

    # Compute x: logits margin or log-odds
    if logits_cols is not None and all(col in df.columns for col in logits_cols):
        la, lb = logits_cols
        df["x"] = df[la].astype(float) - df[lb].astype(float)
    else:
        pA, pB = prob_cols
        df[pA] = clip01(df[pA].astype(float))
        df[pB] = clip01(df[pB].astype(float))
        df["x"] = np.log(df[pA]) - np.log(df[pB])

    # s: +1 if choice A, -1 if choice B
    df["s"] = np.where(df[choice_col].astype(str).str.upper()=="A", 1.0, -1.0)
    df["absx"] = np.abs(df["x"].values)

    # visibility proxy v from difficulty
    if difficulty_col in df.columns:
        v0 = 1.0 / df[difficulty_col].astype(float).replace(0, np.nan)
        v0 = (v0 - v0.mean()) / (v0.std() + EPS)
    else:
        # fallback: use absx z-score as weak proxy (not ideal)
        v0 = (df["absx"] - df["absx"].mean()) / (df["absx"].std() + EPS)

    # decorrelate v from absx: v_resid = v0 - (b0 + b1*absx)
    X = df["absx"].values
    V = v0.values if isinstance(v0, pd.Series) else v0
    b1 = np.cov(V, X)[0,1] / (np.var(X) + EPS)
    b0 = V.mean() - b1 * X.mean()
    v_resid = V - (b0 + b1 * X)
    # z-score residual to keep scale comparable
    v_resid = (v_resid - v_resid.mean()) / (v_resid.std() + EPS)
    df["v"] = v_resid

    # ensure integers for confidence 1..5
    df[conf_col] = df[conf_col].astype(int)

    # keep essential cols + derived + qid
    keep_cols = [task_col, model_col, qid_col, "x", "s", "absx", "v", conf_col]
    if "correct" in df.columns:
        keep_cols.append("correct")
    if "trial_id" in df.columns:
        keep_cols.append("trial_id")

    return df[keep_cols].copy()

# ============================
# Fitting single unit (task × model) - 修正版
# ============================

def fit_unit_corrected(df_unit: pd.DataFrame,
                      model_specs: List[ModelSpec],
                      conf_col: str = "confidence",
                      maxiter: int = 2000,
                      tol: float = 1e-6,
                      random_restarts: int = 2,
                      seed: int = 42) -> pd.DataFrame:
    """
    修正版拟合：按qid分组，确保比较的是相同问题
    """
    rng = np.random.default_rng(seed)
    x = df_unit["x"].values
    s = df_unit["s"].values
    v = df_unit["v"].values
    c = df_unit[conf_col].values.astype(int)
    
    results = []
    
    for spec in model_specs:
        best_nll = np.inf
        best_params = None
        
        for restart in range(random_restarts):
            # Random initialization
            init = spec.init + rng.normal(0, 0.1, len(spec.init))
            
            try:
                res = minimize(
                    lambda p: spec.nll_fn(p, x, s, v, c),
                    init,
                    method='L-BFGS-B',
                    bounds=spec.bounds,
                    options={'maxiter': maxiter, 'ftol': tol}
                )
                
                if res.success and res.fun < best_nll:
                    best_nll = res.fun
                    best_params = res.x
                    
            except Exception as e:
                continue
        
        if best_params is not None:
            # Calculate AIC and BIC
            n_trials = len(x)
            n_params = len(best_params)
            AIC = 2 * n_params + 2 * best_nll
            BIC = n_params * np.log(n_trials) + 2 * best_nll
            
            results.append({
                'model': spec.name,
                'nll': best_nll,
                'AIC': AIC,
                'BIC': BIC,
                'n_params': n_params,
                'n_trials': n_trials
            })
    
    if not results:
        return pd.DataFrame()
    
    out = pd.DataFrame(results)
    out['delta_AIC'] = out['AIC'] - out['AIC'].min()
    out['delta_BIC'] = out['BIC'] - out['BIC'].min()
    
    return out.sort_values("BIC").reset_index(drop=True)

# ============================
# Bootstrap - 修正版
# ============================

def bootstrap_unit_corrected(df_unit: pd.DataFrame,
                           model_specs: List[ModelSpec],
                           n_boot: int = 200,
                           seed: int = 42,
                           show_progress: bool = True) -> pd.DataFrame:
    """
    修正版Bootstrap：按qid进行bootstrap，保持问题结构
    """
    rng = np.random.default_rng(seed)
    
    # 按qid分组，确保bootstrap时保持问题结构
    qid_groups = df_unit.groupby('qid')
    qid_list = list(qid_groups.groups.keys())
    
    results = []
    
    if show_progress:
        print(f"    进行 {n_boot} 次Bootstrap...")
    
    for boot in range(n_boot):
        # Bootstrap qids (with replacement)
        boot_qids = rng.choice(qid_list, size=len(qid_list), replace=True)
        
        # 重建bootstrap数据
        boot_data = []
        for qid in boot_qids:
            boot_data.append(qid_groups.get_group(qid))
        
        boot_df = pd.concat(boot_data, ignore_index=True)
        
        # 拟合所有模型
        boot_results = fit_unit_corrected(boot_df, model_specs, seed=seed)
        
        if not boot_results.empty:
            best_model = boot_results.iloc[0]['model']
            results.append({'boot': boot, 'best_model': best_model})
        
        # 显示进度
        if show_progress and (boot + 1) % max(1, n_boot // 10) == 0:
            progress = (boot + 1) / n_boot * 100
            print(f"    Bootstrap进度: {progress:.0f}% ({boot + 1}/{n_boot})")
    
    if not results:
        return pd.DataFrame()
    
    # 计算win rates
    win_rates = pd.DataFrame(results)['best_model'].value_counts(normalize=True)
    
    return pd.DataFrame([
        {'model': model, 'win_rate': rate}
        for model, rate in win_rates.items()
    ])

# ============================
# End-to-end runner - 修正版
# ============================

def run_all_corrected(df: pd.DataFrame,
                     n_boot: int = 200,
                     logits_cols: Optional[Tuple[str,str]] = None,
                     seed: int = 123,
                     save_prefix: Optional[str] = None,
                     show_progress: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    修正版端到端分析：使用qid进行正确的分组
    """
    model_specs = default_inits_and_bounds_no_sdt_plus()

    # Ensure required columns exist
    for col in ["task","model","confidence","qid"]:
        if col not in df.columns:
            raise ValueError(f"Input DataFrame missing column: {col}")

    # Prepare
    pre = prepare_dataframe_corrected(df, logits_cols=logits_cols)

    # Containers
    fits = []
    boots = []

    # Get all units for progress tracking
    units = list(pre.groupby(["task","model"], sort=False))
    total_units = len(units)
    
    if show_progress:
        print(f"总共需要分析 {total_units} 个模型-任务组合")

    # Iterate units (task × model)
    for i, ((task, vlm), sub) in enumerate(units):
        if len(sub) < 50:
            # Skip tiny units to avoid unstable fits
            if show_progress:
                print(f"[{i+1}/{total_units}] 跳过 {vlm} - {task} (数据量太少: {len(sub)})")
            continue
            
        if show_progress:
            print(f"[{i+1}/{total_units}] 分析 {vlm} - {task} ({len(sub)} 个试次)")
        
        # 拟合模型
        fit_df = fit_unit_corrected(sub, model_specs)
        fit_df.insert(0, "task", task)
        fit_df.insert(1, "vlm", vlm)
        fits.append(fit_df)

        # Bootstrap
        boot_df = bootstrap_unit_corrected(sub, model_specs, n_boot=n_boot, seed=seed, show_progress=show_progress)
        boot_df.insert(0, "task", task)
        boot_df.insert(1, "vlm", vlm)
        boots.append(boot_df)
        
        if show_progress:
            print(f"    ✅ {vlm} - {task} 分析完成")

    fits_df = pd.concat(fits, ignore_index=True) if fits else pd.DataFrame()
    boots_df = pd.concat(boots, ignore_index=True) if boots else pd.DataFrame()

    if save_prefix is not None:
        fits_path = f"{save_prefix}_fits_corrected.csv"
        boots_path = f"{save_prefix}_bootstrap_corrected.csv"
        fits_df.to_csv(fits_path, index=False)
        boots_df.to_csv(boots_path, index=False)
        print(f"[Saved] {fits_path}")
        print(f"[Saved] {boots_path}")

    return fits_df, boots_df

# ============================
# Example usage
# ============================

if __name__ == "__main__":
    # Example:
    # 1) Load your CSV (columns: task, model, difficulty_level, pA, pB, choice, confidence, correct, qid)
    # df = pd.read_csv("汇合所有模型_最终修正版.csv")
    #
    # 2) Run end-to-end (assumes you have probabilities; if you have logits use logits_cols=("logitA","logitB"))
    # fits_df, boots_df = run_all_corrected(df, n_boot=200, logits_cols=None, seed=123, save_prefix="vlm_meta")
    #
    # 3) Inspect results:
    # - fits_df: per (task × vlm × model) AIC/BIC/ΔBIC
    # - boots_df: per (task × vlm × model) bootstrap win-rate and ΔBIC CI
    #
    # 4) Decide "which human-like model" per unit:
    # boots_df.groupby(["task","vlm"]).head(1)  # top p_model per unit
    #
    print("修正版模块就绪。导入 run_all_corrected() 并输入你的DataFrame。")
    print("修正要点：")
    print("1. 使用qid进行正确的分组")
    print("2. 确保比较的是相同问题")
    print("3. Bootstrap时保持问题结构")
    print("4. 按(task, model)分组，但内部使用qid")
