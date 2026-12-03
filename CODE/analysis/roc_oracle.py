"""Empirical ROC operating-point and weighted threshold utilities.

Depends only on the Python standard library and NumPy so verification and
plotting utilities run without PyTorch. Evaluates false-positive budgets and
weighted recall in exact rational arithmetic.
"""
from __future__ import annotations

from fractions import Fraction
import math
import sys
import numpy as np

__all__ = [
    "fp_budget_mask",
    "oracle_test_tpr_at_fpr",
    "weighted_tpr_at_fpr",
    "presorted_weighted_tpr",
    "bootstrap_admissible_counts",
    "select_weighted_fpr_cutoff",
]

_EPS64 = float(np.finfo(np.float64).eps)
_MAX_F64 = Fraction.from_float(sys.float_info.max)


def _cap_fraction(alpha: float) -> Fraction:
    a = float(alpha)
    if not math.isfinite(a):
        raise ValueError(f"alpha must be finite, got {alpha!r}")
    return Fraction(str(a))


def _rational(x) -> Fraction:
    if isinstance(x, bool):
        return Fraction(int(x))
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    if isinstance(x, Fraction):
        return x
    return Fraction.from_float(float(x))


def _as_weight_array(w) -> np.ndarray:
    """Convert 1-D weight input to ndarray without rounding large ints in Python lists."""
    if isinstance(w, np.ndarray):
        return w
    seq = list(w)
    if not seq:
        return np.asarray(seq, dtype=np.float64)
    has_int = any(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in seq)
    has_float = any(isinstance(x, (float, np.floating)) for x in seq)
    has_other = any(isinstance(x, Fraction) for x in seq)
    has_huge_int = any(
        isinstance(x, (int, np.integer)) and not isinstance(x, bool) and abs(int(x)) >= (1 << 52)
        for x in seq
    )
    if has_other or has_huge_int or (has_int and has_float):
        arr = np.empty(len(seq), dtype=object)
        arr[:] = seq
        return arr
    return np.asarray(seq)


def _safe_float(f: Fraction) -> float:
    if f > _MAX_F64:
        return math.inf
    if f < -_MAX_F64:
        return -math.inf
    return float(f)


def _object_scores(values) -> np.ndarray:
    # Python compares an int and a binary float without first rounding the int.
    # NumPy integer scalars in an object array must also use that comparison.
    return np.asarray([v.item() if isinstance(v, np.generic) else v for v in values], dtype=object)


def _score_array(values) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype.kind in "biuf":
        return values
    return _object_scores(values)


def _comparable_scores(negative, positive) -> tuple[np.ndarray, np.ndarray]:
    neg, pos = _score_array(negative), _score_array(positive)
    common = np.result_type(neg.dtype, pos.dtype)
    if common.kind in "biu" or neg.dtype.kind == pos.dtype.kind == "f":
        return neg.astype(common, copy=False), pos.astype(common, copy=False)
    # int64/uint64 and mixed integer/float inputs have no lossless NumPy
    # promotion in general. searchsorted needs both operands in the same domain.
    return _object_scores(neg), _object_scores(pos)


def _descending_order(scores: np.ndarray) -> np.ndarray:
    # Reverse both the input and the stable ascending permutation to keep ties
    # in input order, without negating unsigned values or the minimum signed int.
    return len(scores) - 1 - np.argsort(scores[::-1], kind="stable")[::-1]


def _is_pure_int_array(arr: np.ndarray) -> bool:
    if arr.dtype.kind in ("i", "u"):
        return True
    if arr.dtype == object and arr.size > 0:
        return all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in arr.flat)
    return False


def _positive_mask(w_arr: np.ndarray) -> np.ndarray:
    if w_arr.dtype == object:
        return np.fromiter((_rational(x) > 0 for x in w_arr), dtype=bool, count=len(w_arr))
    return w_arr > 0


def _sum_fractions_tree(fracs: list[Fraction]) -> Fraction:
    """Pairwise summation of Fractions to keep intermediate denominators balanced."""
    if not fracs:
        return Fraction(0)
    cur = list(fracs)
    while len(cur) > 1:
        nxt = [cur[i] + cur[i + 1] for i in range(0, len(cur) - 1, 2)]
        if len(cur) % 2 == 1:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


def _exact_block_fractions(wn_o: np.ndarray, grp_starts: np.ndarray) -> tuple[list[Fraction], Fraction]:
    """Exact per-block cumulative Fractions and total Fraction for positive weights."""
    n = len(wn_o)
    ends = list(grp_starts[1:]) + [n]
    if wn_o.dtype == object or _is_pure_int_array(wn_o):
        cum: list[Fraction] = []
        running = Fraction(0)
        for s, e in zip(grp_starts, ends):
            running += _sum_fractions_tree([_rational(x) for x in wn_o[s:e]])
            cum.append(running)
        return cum, (cum[-1] if cum else Fraction(0))

    wn_f = np.asarray(wn_o, dtype=np.float64)
    vals, inv = np.unique(wn_f, return_inverse=True)
    if len(vals) <= 64:
        frac_vals = [Fraction.from_float(float(v)) for v in vals]
        n_blocks = len(grp_starts)
        cum_counts = np.empty((len(vals), n_blocks), dtype=np.int64)
        for m in range(len(vals)):
            ind = (inv == m).astype(np.int64)
            cum_counts[m] = np.add.reduceat(ind, grp_starts).cumsum()
        cum = [
            sum((int(cum_counts[m, k]) * frac_vals[m] for m in range(len(vals)) if cum_counts[m, k]), Fraction(0))
            for k in range(n_blocks)
        ]
        return cum, (cum[-1] if cum else Fraction(0))

    cum = []
    running_f = Fraction(0)
    for s, e in zip(grp_starts, ends):
        running_f += _sum_fractions_tree([Fraction.from_float(float(x)) for x in wn_f[s:e]])
        cum.append(running_f)
    return cum, running_f


def _admissible_block_index(
    wn_o: np.ndarray, grp_starts: np.ndarray, alpha: float
) -> tuple[int, float]:
    """Return (last_admissible_block_index_or_-1, realised_fp_weight_float) for positive weights."""
    n_blocks = len(grp_starts)
    if n_blocks == 0:
        return -1, 0.0
    cap = _cap_fraction(alpha)
    if cap <= 0:
        return -1, 0.0

    # 1. Mixed/object arrays: preserve exact per-element type without float64 coercion
    if wn_o.dtype == object:
        cum_frac, tot_frac = _exact_block_fractions(wn_o, grp_starts)
        if cap >= 1:
            return n_blocks - 1, _safe_float(tot_frac)
        p, q = cap.numerator, cap.denominator
        rhs = p * tot_frac
        r = -1
        for k, cf in enumerate(cum_frac):
            if q * cf <= rhs:
                r = k
            else:
                break
        return (r, _safe_float(cum_frac[r])) if r >= 0 else (-1, 0.0)

    # 2. Pure integer arrays (any byte order, signed or unsigned)
    if wn_o.dtype.kind in ("i", "u"):
        max_v = int(wn_o.max()) if len(wn_o) > 0 else 0
        p, q = cap.numerator, cap.denominator
        safe_i64 = (
            max_v <= (1 << 52) // max(1, len(wn_o))
            and (cap >= 1 or q <= (1 << 62))
        )
        if safe_i64:
            w_i64 = wn_o.astype(np.int64)
            u_cum = np.add.reduceat(w_i64, grp_starts).cumsum()
            tot_i = int(u_cum[-1])
            if cap >= 1:
                return n_blocks - 1, float(tot_i)
            if tot_i == 0 or p <= (1 << 61) // tot_i:
                budget = (p * tot_i) // q
                valid = np.flatnonzero(u_cum <= budget)
                if len(valid) == 0:
                    return -1, 0.0
                r = int(valid[-1])
                return r, float(u_cum[r])

        ends = list(grp_starts[1:]) + [len(wn_o)]
        u_cum_py: list[int] = []
        running = 0
        for s, e in zip(grp_starts, ends):
            for x in wn_o[s:e]:
                running += int(x)
            u_cum_py.append(running)
        tot_py = u_cum_py[-1]
        if cap >= 1:
            return n_blocks - 1, _safe_float(Fraction(tot_py))
        budget_py = (p * tot_py) // q
        r = -1
        for k, c in enumerate(u_cum_py):
            if c <= budget_py:
                r = k
            else:
                break
        return (r, _safe_float(Fraction(u_cum_py[r]))) if r >= 0 else (-1, 0.0)

    # 3. Floating-point arrays: guard against extreme exponents before float64 summation
    wn_f = np.asarray(wn_o, dtype=np.float64)
    _, exp_max = math.frexp(float(wn_f.max()))
    _, exp_min = math.frexp(float(wn_f.min()))
    if exp_max > 960 or exp_min < -960 or (exp_max - exp_min) > 960:
        cum_frac, tot_frac = _exact_block_fractions(wn_f, grp_starts)
        if cap >= 1:
            return n_blocks - 1, _safe_float(tot_frac)
        p, q = cap.numerator, cap.denominator
        rhs = p * tot_frac
        r = -1
        for k, cf in enumerate(cum_frac):
            if q * cf <= rhs:
                r = k
            else:
                break
        return (r, _safe_float(cum_frac[r])) if r >= 0 else (-1, 0.0)

    u_cum_f = np.add.reduceat(wn_f, grp_starts).cumsum()
    tot_f = float(math.fsum(wn_f))
    if cap >= 1:
        _, tot_exact = _exact_block_fractions(wn_f, grp_starts)
        return n_blocks - 1, _safe_float(tot_exact)

    target_f = float(cap) * tot_f
    guard = max(1e-9, 64.0 * len(wn_f) * _EPS64) * tot_f
    if not np.any(np.abs(u_cum_f - target_f) <= guard):
        valid = np.flatnonzero(u_cum_f <= target_f)
        if len(valid) == 0:
            return -1, 0.0
        r = int(valid[-1])
        return r, float(u_cum_f[r])

    cum_frac, tot_frac = _exact_block_fractions(wn_f, grp_starts)
    p, q = cap.numerator, cap.denominator
    rhs = p * tot_frac
    r = -1
    for k, cf in enumerate(cum_frac):
        if q * cf <= rhs:
            r = k
        else:
            break
    return (r, _safe_float(cum_frac[r])) if r >= 0 else (-1, 0.0)


def fp_budget_mask(cum_fp, total, alpha: float) -> np.ndarray:
    """Exact boolean mask of admissible cumulative false-positive weights (q * cum_fp <= p * total)."""
    cum_arr = np.asarray(cum_fp) if isinstance(cum_fp, np.ndarray) else np.asarray(cum_fp, dtype=object)
    cap = _cap_fraction(alpha)
    if cap < 0:
        return np.zeros(cum_arr.shape, dtype=bool)
    p, q = cap.numerator, cap.denominator
    tot_arr = np.asarray(total) if isinstance(total, np.ndarray) else np.asarray(total, dtype=object)
    flat_c = cum_arr.reshape(-1)
    flat_t = np.broadcast_to(tot_arr, cum_arr.shape).reshape(-1)
    out = np.fromiter(
        (q * _rational(c) <= p * _rational(t) for c, t in zip(flat_c, flat_t)),
        dtype=bool,
        count=flat_c.size,
    )
    return out.reshape(cum_arr.shape)


def oracle_test_tpr_at_fpr(y_test: np.ndarray, s_test: np.ndarray, max_fpr: float) -> float:
    """Exact non-operational empirical ROC supremum TPR at FPR <= max_fpr (unit weights)."""
    y_arr = np.asarray(y_test, dtype=np.int64)
    s_arr = _score_array(s_test)
    sn = s_arr[y_arr == 0]
    sp = s_arr[y_arr == 1]
    if len(sn) == 0 or len(sp) == 0:
        return 0.0
    sn_o = np.sort(sn)[::-1]
    diffs = np.r_[True, sn_o[1:] != sn_o[:-1]]
    grp_starts = np.flatnonzero(diffs)
    u_scores = sn_o[grp_starts]
    r, _ = _admissible_block_index(np.ones(len(sn_o), dtype=np.int64), grp_starts, max_fpr)
    if r < 0:
        return float(Fraction(int((sp > u_scores[0]).sum()), len(sp)))
    if r + 1 >= len(u_scores):
        return 1.0
    return float(Fraction(int((sp > u_scores[r + 1]).sum()), len(sp)))


def _exact_tprs_at_indices(wp_a: np.ndarray, idx_list: list[int]) -> list[float]:
    """Compute exact rational float(sum(wp_a[idx:]) / sum(wp_a)) for each requested index."""
    n = len(wp_a)
    if _is_pure_int_array(wp_a) and wp_a.dtype != object:
        max_v = int(wp_a.max()) if n > 0 else 0
        if max_v <= (1 << 52) // max(1, n):
            w_i64 = wp_a.astype(np.int64)
            suf_i = np.r_[w_i64[::-1].cumsum()[::-1], 0]
            tot_i = int(suf_i[0])
            return [float(Fraction(int(suf_i[idx]), tot_i)) for idx in idx_list]

    if wp_a.dtype != object and not _is_pure_int_array(wp_a):
        wp_f = np.asarray(wp_a, dtype=np.float64)
        vals, inv = np.unique(wp_f, return_inverse=True)
        if len(vals) <= 64:
            fvals = [Fraction.from_float(float(v)) for v in vals]
            tot_counts = np.bincount(inv, minlength=len(vals))
            tot_f = sum((int(tot_counts[m]) * fvals[m] for m in range(len(vals)) if tot_counts[m]), Fraction(0))
            out: list[float] = []
            for idx in idx_list:
                if idx <= 0:
                    out.append(1.0)
                elif idx >= n:
                    out.append(0.0)
                else:
                    sub_counts = np.bincount(inv[idx:], minlength=len(vals))
                    num_f = sum((int(sub_counts[m]) * fvals[m] for m in range(len(vals)) if sub_counts[m]), Fraction(0))
                    out.append(float(num_f / tot_f))
            return out

    # General arbitrary-weight exact Fraction path (pairwise tree summation)
    f_all = [_rational(x) for x in wp_a]
    tot_f = _sum_fractions_tree(f_all)
    out_gen: list[float] = []
    cache: dict[int, float] = {0: 1.0, n: 0.0}
    for idx in idx_list:
        if idx not in cache:
            cache[idx] = float(_sum_fractions_tree(f_all[idx:]) / tot_f)
        out_gen.append(cache[idx])
    return out_gen


def presorted_weighted_tpr(
    sn_desc,
    wn_desc,
    sp_asc,
    wp_asc,
    alphas: tuple[float, ...] = (0.001, 0.01, 0.05),
    return_fp: bool = False,
):
    """Weighted ROC supremum TPR for pre-sorted benign (descending) / attack (ascending) scores."""
    sn_arr, sp_arr = _comparable_scores(sn_desc, sp_asc)
    wn_arr = _as_weight_array(wn_desc)
    wp_arr = _as_weight_array(wp_asc)
    mask_n = _positive_mask(wn_arr)
    mask_p = _positive_mask(wp_arr)
    if not np.any(mask_n) or not np.any(mask_p):
        zeros = [0.0 for _ in alphas]
        return (zeros, list(zeros)) if return_fp else zeros
    sn_o, wn_o = sn_arr[mask_n], wn_arr[mask_n]
    sp_a, wp_a = sp_arr[mask_p], wp_arr[mask_p]
    diffs = np.r_[True, sn_o[1:] != sn_o[:-1]]
    grp_starts = np.flatnonzero(diffs)
    u_scores = sn_o[grp_starts]

    idx_list: list[int] = []
    fp_ws: list[float] = []
    for alpha in alphas:
        r, fp_w = _admissible_block_index(wn_o, grp_starts, alpha)
        if r < 0:
            idx_p = int(np.searchsorted(sp_a, u_scores[0], side="right"))
        elif r + 1 >= len(u_scores):
            idx_p = 0
        else:
            idx_p = int(np.searchsorted(sp_a, u_scores[r + 1], side="right"))
        idx_list.append(idx_p)
        fp_ws.append(fp_w)
    tprs = _exact_tprs_at_indices(wp_a, idx_list)
    return (tprs, fp_ws) if return_fp else tprs


def weighted_tpr_at_fpr(
    s_neg,
    w_neg,
    s_pos,
    w_pos,
    alphas: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> tuple[list[float], list[float]]:
    """Return (tpr_list, realised_fp_weight_list) for the weighted ROC supremum at FPR <= alpha."""
    s_neg_a = _score_array(s_neg)
    w_neg_a = _as_weight_array(w_neg)
    s_pos_a = _score_array(s_pos)
    w_pos_a = _as_weight_array(w_pos)
    order_n = _descending_order(s_neg_a)
    order_p = np.argsort(s_pos_a, kind="mergesort")
    return presorted_weighted_tpr(
        s_neg_a[order_n], w_neg_a[order_n], s_pos_a[order_p], w_pos_a[order_p], alphas, return_fp=True
    )


def bootstrap_admissible_counts(
    cum_wn,
    alphas: tuple[float, ...],
    *,
    integral: bool | None = None,
) -> list[np.ndarray]:
    """Per-resample counts of admissible distinct benign scores for a (B x U) cumulative matrix.

    Supports any byte order (``<u8``, ``>u8``, ``<i8``, ``>i8``), unsigned values
    ``>= 2**63``, ``dtype=object`` big-ints, ``alpha == 0.0`` leading zeros, and
    arbitrary tiny denominators such as ``1e-20`` without overflow.
    """
    cum_arr = cum_wn if isinstance(cum_wn, np.ndarray) else np.asarray(cum_wn, dtype=object)
    B, U = cum_arr.shape
    is_int = bool(integral) if integral is not None else _is_pure_int_array(cum_arr)
    if is_int:
        can_i64 = cum_arr.dtype != object
        if can_i64 and cum_arr.size > 0:
            if cum_arr.dtype.kind in ("i", "u"):
                can_i64 = int(cum_arr.max()) <= (1 << 62) and int(cum_arr.min()) >= -(1 << 62)
            elif cum_arr.dtype.kind == "f":
                can_i64 = float(cum_arr.max()) <= float(1 << 52) and float(cum_arr.min()) >= -float(1 << 52)
        if can_i64:
            cum_i = (
                cum_arr.astype(np.int64)
                if cum_arr.dtype.kind in ("i", "u")
                else np.rint(cum_arr).astype(np.int64)
            )
            tot_i = cum_i[:, -1:]
            max_tot = int(tot_i.max()) if tot_i.size else 0
            out: list[np.ndarray] = []
            for alpha in alphas:
                cap = _cap_fraction(alpha)
                if cap < 0:
                    out.append(np.zeros(B, dtype=np.int64))
                elif cap >= 1:
                    out.append((cum_i <= tot_i).sum(axis=1))
                else:
                    p, q = cap.numerator, cap.denominator
                    if (max_tot <= 0 or p <= (1 << 61) // max_tot) and q <= (1 << 62):
                        budget = (p * tot_i) // q
                        out.append((cum_i <= budget).sum(axis=1))
                    else:
                        out.append(
                            np.array(
                                [sum(int(c) <= (p * int(row[-1])) // q for c in row) for row in cum_i],
                                dtype=np.int64,
                            )
                        )
            return out

        rows_py = [[int(x) for x in row] for row in cum_arr]
        out_py: list[np.ndarray] = []
        for alpha in alphas:
            cap = _cap_fraction(alpha)
            if cap < 0:
                out_py.append(np.zeros(B, dtype=np.int64))
            else:
                p, q = cap.numerator, cap.denominator
                out_py.append(
                    np.array([sum(q * c <= p * row[-1] for c in row) for row in rows_py], dtype=np.int64)
                )
        return out_py

    return [fp_budget_mask(cum_arr, cum_arr[:, -1:], alpha).sum(axis=1) for alpha in alphas]


def select_weighted_fpr_cutoff(
    neg_scores, neg_weights, max_fpr: float = 0.01
) -> int | float:
    """Operational weighted source cutoff: lowest tie-safe benign score with exact weighted FPR <= max_fpr."""
    scores = _score_array(neg_scores)
    w = _as_weight_array(neg_weights)
    mask = _positive_mask(w)
    s, w = scores[mask], w[mask]
    if len(s) == 0:
        raise ValueError("cannot select weighted FPR cutoff without positive-weight negatives")
    order = _descending_order(s)
    s_ord, w_ord = s[order], w[order]
    diffs = np.r_[True, s_ord[1:] != s_ord[:-1]]
    grp_starts = np.flatnonzero(diffs)
    u_scores = s_ord[grp_starts]
    r, _ = _admissible_block_index(w_ord, grp_starts, max_fpr)
    bound = u_scores[max(0, r)]
    if isinstance(bound, np.generic):
        bound = bound.item()
    if r >= 0:
        return bound
    if bound == math.inf:
        raise ValueError("no inclusive cutoff can exclude a positive-infinity benign score")
    if scores.dtype.kind == "f":
        with np.errstate(over="ignore"):
            return np.nextafter(scores.dtype.type(bound), scores.dtype.type(np.inf)).item()
    # Retain the binary64 successor for ordinary score magnitudes: thresholds
    # calibrated on integer values can still be applied to floating scores.
    # At large magnitudes the next integer may be closer than the next float.
    try:
        rounded = float(bound)
    except OverflowError:
        rounded = math.inf if bound > 0 else -math.inf
    above = rounded if rounded > bound else math.nextafter(rounded, math.inf)
    if bound == -math.inf or (scores.dtype == object and not any(isinstance(v, int) for v in scores)):
        return above
    return min(math.floor(bound) + 1, above)
