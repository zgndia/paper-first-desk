#!/usr/bin/env python3
"""Paper-First Desk: deterministic plain-code helpers for honest backtesting.

Standard library only. The model proposes and explains; this script checks,
sizes, judges and records. It refuses live mode by design.

Subcommands: init, check-data, regime, backtest, judge, allocate, guard,
paper-order, auditor, brief. Every command prints JSON (brief also writes
reports/brief.md). Exit code 0 means pass/ok, 2 means blocked/rejected.
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone

DEFAULT_CONFIG = {
    "mode": "paper",
    "market": None,
    "timeframe": "1d",
    "account_size": 10000,
    "account_peak": 10000,
    "account_current": 10000,
    "risk_per_trade_pct": 0.5,
    "daily_loss_limit_pct": 2.0,
    "daily_loss_pct": 0.0,
    "max_open_risk_pct": 2.0,
    "open_risk_pct": 0.0,
    "drawdown_stop_pct": 15.0,
    "allocation_cap_pct": 35.0,
    "target_volatility": 0.15,
    "periods_per_year": 365,
    "fee_bps_per_side": 10,
    "slippage_bps_per_side": 5,
    "max_price_age_hours": 36,
    "allowlist": [],
}


def emit(obj, code=0):
    print(json.dumps(obj, indent=2, sort_keys=True))
    return code


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def parse_ts(text):
    text = (text or "").strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def stdev(xs):
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def sharpe(returns, periods_per_year):
    sd = stdev(returns)
    if sd == 0 or not returns:
        return 0.0
    return mean(returns) / sd * math.sqrt(periods_per_year)


def max_drawdown(returns):
    equity = 1.0
    peak = 1.0
    worst = 0.0
    for r in returns:
        equity *= 1.0 + r
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1.0)
    return worst


def total_return(returns):
    equity = 1.0
    for r in returns:
        equity *= 1.0 + r
    return equity - 1.0


def correlation(xs, ys):
    if len(xs) != len(ys) or len(xs) < 3:
        return 0.0
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def price_series(rows, symbol=None):
    """Return sorted [(datetime, close)] for one symbol."""
    symbols = sorted({r.get("symbol", "") for r in rows})
    chosen = symbol or (symbols[0] if symbols else None)
    series = []
    for r in rows:
        if r.get("symbol", "") != chosen:
            continue
        series.append((parse_ts(r["timestamp"]), float(r["close"])))
    series.sort(key=lambda item: item[0])
    return chosen, series


# ---------------------------------------------------------------- init

def cmd_init(args):
    project = args.project
    created = []
    for sub in ["data/clean", "data/blocked", "reports"]:
        path = os.path.join(project, sub)
        os.makedirs(path, exist_ok=True)
        created.append(path)
    files = {
        "config.json": json.dumps(DEFAULT_CONFIG, indent=2) + "\n",
        "reports/ideas.md": (
            "# Ideas\n\nAt most 5 a night. Each idea: source, exact entry, exit, "
            "stop, who pays, expected profit after fees. Log dropped ideas too.\n"
        ),
        "reports/lessons.md": "# Lessons\n\nOne lesson a night from the Auditor.\n",
        "reports/trials.csv": "timestamp,strategy,params,sharpe,t_stat,trades,verdict\n",
        "reports/fills.csv": (
            "order_id,timestamp,symbol,side,quantity,planned_price,fill_price,fee,strategy\n"
        ),
    }
    for rel, content in files.items():
        path = os.path.join(project, rel)
        if not os.path.exists(path):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(content)
            created.append(path)
    return emit({"project": project, "created_or_present": created, "mode": "paper"})


# ---------------------------------------------------------------- data

def cmd_check_data(args):
    rows = read_rows(args.csv)
    if not rows:
        return emit({
            "rows_checked": 0,
            "second_source_rows_compared": 0,
            "blocked": [{"row": None, "key": None, "problems": ["no data rows"]}],
            "confirmed_outliers": [],
            "second_source_disagreements": [],
            "verdict": "BLOCKED",
        }, 2)
    blocked = []
    seen = set()
    closes_by_symbol = {}
    last_ts_by_symbol = {}
    for i, r in enumerate(rows):
        problems = []
        key = (r.get("timestamp", ""), r.get("symbol", ""))
        if key in seen:
            problems.append("duplicate timestamp+symbol")
        seen.add(key)
        if not r.get("source"):
            problems.append("missing source")
        try:
            ts = parse_ts(r.get("timestamp", ""))
            o, h, lo, c = (float(r[k]) for k in ("open", "high", "low", "close"))
            volume = float(r.get("volume") or 0)
        except (ValueError, KeyError):
            problems.append("unparseable timestamp or OHLCV")
            blocked.append({"row": i, "key": key, "problems": problems})
            continue
        symbol = r.get("symbol", "")
        prev_ts = last_ts_by_symbol.get(symbol)
        if prev_ts is not None and ts < prev_ts:
            problems.append(f"timestamps out of order for {symbol}")
        last_ts_by_symbol[symbol] = ts
        if min(o, h, lo, c) <= 0:
            problems.append("non-positive price")
        if h < max(o, c) or lo > min(o, c) or h < lo:
            problems.append("OHLC inconsistent")
        if volume < 0:
            problems.append("negative volume")
        closes_by_symbol.setdefault(r.get("symbol", ""), []).append((i, key, c))
        if problems:
            blocked.append({"row": i, "key": key, "problems": problems})

    # Second-source agreement on the overlapping range only. A longer
    # primary history is reported, not treated as disagreement.
    disagreements = []
    confirmed = set()
    compared = 0
    if args.second:
        other = {(r.get("timestamp", ""), r.get("symbol", "")): r
                 for r in read_rows(args.second)}
        for r in rows:
            key = (r.get("timestamp", ""), r.get("symbol", ""))
            if key not in other:
                continue
            compared += 1
            try:
                a, b = float(r["close"]), float(other[key]["close"])
            except (ValueError, KeyError):
                continue
            if a and abs(a - b) / a * 100 > args.tolerance_pct:
                disagreements.append({
                    "key": key,
                    "problems": [f"sources disagree by {abs(a - b) / a * 100:.2f}% "
                                 f"(tolerance {args.tolerance_pct}%)"],
                })
            else:
                confirmed.add(key)

    # Outlier check on daily log returns with median absolute deviation.
    # Raw price levels trend too much for a level check; a typo shows up as
    # an extreme return. Extreme moves confirmed by the second source are
    # real crashes or rallies and pass, listed separately.
    confirmed_outliers = []
    for symbol, items in closes_by_symbol.items():
        items = sorted(items, key=lambda item: item[1][0])
        if len(items) < 30:
            continue
        log_returns = [math.log(items[i][2] / items[i - 1][2])
                       for i in range(1, len(items))]
        med = statistics.median(log_returns)
        mad = statistics.median([abs(x - med) for x in log_returns])
        if mad == 0:
            continue
        for idx, ret in enumerate(log_returns, start=1):
            score = 0.6745 * (ret - med) / mad
            if abs(score) > 3.5 and abs(ret) > 0.20:
                i, key, _ = items[idx]
                entry = {"row": i, "key": key,
                         "problems": [f"outlier return {ret * 100:.1f}% "
                                      f"(MAD score {score:.1f})"]}
                if key in confirmed:
                    entry["problems"] = [p + ", confirmed by second source"
                                         for p in entry["problems"]]
                    confirmed_outliers.append(entry)
                else:
                    entry["problems"] = [p + ", needs second-source confirmation"
                                         for p in entry["problems"]]
                    blocked.append(entry)

    ok = not blocked and not disagreements
    return emit({
        "rows_checked": len(rows),
        "second_source_rows_compared": compared,
        "blocked": blocked,
        "confirmed_outliers": confirmed_outliers,
        "second_source_disagreements": disagreements,
        "verdict": "CLEAN" if ok else "BLOCKED",
    }, 0 if ok else 2)


# ---------------------------------------------------------------- regime

def cmd_regime(args):
    rows = read_rows(args.csv)
    symbol, series = price_series(rows, args.symbol)
    closes = [c for _, c in series]
    returns = [closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes))]
    if len(returns) < 10:
        return emit({"error": "need at least 11 closes for a regime estimate"}, 2)
    lam = 0.94
    var = returns[0] ** 2
    for r in returns[1:]:
        var = lam * var + (1 - lam) * r ** 2
    ann_vol = math.sqrt(var * args.periods_per_year)
    size = min(1.0, args.target_vol / ann_vol) if ann_vol else 1.0
    label = "calm" if ann_vol <= args.target_vol else (
        "wild" if ann_vol > 2 * args.target_vol else "normal")
    return emit({
        "symbol": symbol,
        "as_of": series[-1][0].isoformat(),
        "annualised_volatility": round(ann_vol, 4),
        "target_volatility": args.target_vol,
        "size": round(size, 4),
        "label": label,
    })


# ---------------------------------------------------------------- backtest

def positions_for(closes, strategy, fast, slow, dip_pct, hold_days):
    """Position decided at close t, applied to return t -> t+1. Long/flat only."""
    pos = [0] * len(closes)
    if strategy == "trend":
        for t in range(len(closes)):
            if t + 1 < slow:
                continue
            fast_ma = mean(closes[t + 1 - fast:t + 1])
            slow_ma = mean(closes[t + 1 - slow:t + 1])
            pos[t] = 1 if fast_ma > slow_ma else 0
    elif strategy == "reversal":
        hold_until = -1
        for t in range(len(closes)):
            if t + 1 >= slow:
                ma = mean(closes[t + 1 - slow:t + 1])
                if closes[t] < ma * (1 - dip_pct / 100.0):
                    hold_until = t + hold_days
            pos[t] = 1 if t <= hold_until else 0
    else:
        raise ValueError(f"unknown strategy {strategy}")
    return pos


def cmd_backtest(args):
    rows = read_rows(args.csv)
    symbol, series = price_series(rows, args.symbol)
    closes = [c for _, c in series]
    if len(closes) < args.slow + 30:
        return emit({"error": f"need at least {args.slow + 30} closes, got {len(closes)}"}, 2)
    pos = positions_for(closes, args.strategy, args.fast, args.slow, args.dip_pct, args.hold_days)
    cost_rate = (args.fee_bps + args.slippage_bps) / 10000.0

    strat_returns, asset_returns, entries = [], [], []
    prev_pos = 0
    fees_paid = 0.0
    for t in range(len(closes) - 1):
        asset_ret = closes[t + 1] / closes[t] - 1.0
        change = abs(pos[t] - prev_pos)
        cost = change * cost_rate
        fees_paid += cost
        strat_returns.append(pos[t] * asset_ret - cost)
        asset_returns.append(asset_ret)
        if pos[t] == 1 and prev_pos == 0:
            entries.append(t)
        prev_pos = pos[t]

    # Walk-forward: only check windows after train + gap count as evidence.
    start = args.train_days + args.gap_days
    walk_forward = start + args.check_days <= len(strat_returns)
    if walk_forward:
        seg_strat = strat_returns[start:]
        seg_asset = asset_returns[start:]
        seg_trades = sum(1 for t in entries if t >= start)
    else:
        seg_strat, seg_asset, seg_trades = strat_returns, asset_returns, len(entries)

    years = len(seg_strat) / args.periods_per_year
    strat_sharpe = sharpe(seg_strat, args.periods_per_year)
    result = {
        "symbol": symbol,
        "strategy": args.strategy,
        "params": {"fast": args.fast, "slow": args.slow,
                   "dip_pct": args.dip_pct, "hold_days": args.hold_days},
        "walk_forward": walk_forward,
        "check_days": len(seg_strat),
        "trades": seg_trades,
        "total_return": round(total_return(seg_strat), 4),
        "buyhold_total_return": round(total_return(seg_asset), 4),
        "sharpe": round(strat_sharpe, 3),
        "buyhold_sharpe": round(sharpe(seg_asset, args.periods_per_year), 3),
        "t_stat": round(strat_sharpe * math.sqrt(years), 3) if years else 0.0,
        "max_drawdown": round(max_drawdown(seg_strat), 4),
        "worst_day": round(min(seg_strat), 4) if seg_strat else 0.0,
        "costs_paid_fraction": round(fees_paid, 4),
        "fee_bps_per_side": args.fee_bps,
        "slippage_bps_per_side": args.slippage_bps,
    }
    if not walk_forward:
        result["warning"] = ("history too short for walk-forward; full-period result "
                             "is exploration, not evidence")
    if args.log_trial:
        exists = os.path.exists(args.log_trial)
        with open(args.log_trial, "a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if not exists:
                writer.writerow(["timestamp", "strategy", "params", "sharpe", "t_stat", "trades", "verdict"])
            writer.writerow([datetime.now(timezone.utc).isoformat(), args.strategy,
                             json.dumps(result["params"]), result["sharpe"],
                             result["t_stat"], result["trades"], ""])
        result["logged_trial_to"] = args.log_trial
    return emit(result)


# ---------------------------------------------------------------- judge

def pass_mark(trials):
    trials = max(1, trials)
    quantile = statistics.NormalDist().inv_cdf(1 - 0.05 / trials)
    return max(3.0, quantile)


def cmd_judge(args):
    if args.trials < 1:
        return emit({"error": f"trials must be >= 1, got {args.trials}"}, 2)
    if args.trades < 0:
        return emit({"error": f"trades must be >= 0, got {args.trades}"}, 2)
    for name, value in (
        ("t-stat", args.t_stat),
        ("sharpe", args.sharpe),
        ("buyhold-sharpe", args.buyhold_sharpe),
    ):
        if not math.isfinite(value):
            return emit({"error": f"{name} must be finite, got {value}"}, 2)
    mark = pass_mark(args.trials)
    reasons = []
    if args.t_stat < mark:
        reasons.append(f"t-stat {args.t_stat} below pass mark {mark:.2f} for {args.trials} trials")
    if args.sharpe <= args.buyhold_sharpe:
        reasons.append(f"Sharpe {args.sharpe} does not beat buy-and-hold {args.buyhold_sharpe} after costs")
    if reasons:
        verdict = "REJECTED"
    elif args.trades < args.min_trades:
        verdict = "INSUFFICIENT"
        reasons.append(f"only {args.trades} trades, need {args.min_trades} before acceptance")
    else:
        verdict = "ACCEPTED"
        reasons.append("beats the luck pass mark and buy-and-hold after costs")
    return emit({
        "verdict": verdict,
        "pass_mark": round(mark, 3),
        "trials_counted": args.trials,
        "reasons": reasons,
    }, 0 if verdict == "ACCEPTED" else 2)


# ---------------------------------------------------------------- allocate

def cmd_allocate(args):
    rows = read_rows(args.csv)
    if not rows:
        return emit({"error": "empty returns file"}, 2)
    names = [k for k in rows[0].keys() if k != "timestamp"]
    series = {n: [float(r[n]) for r in rows] for n in names}
    vols = {n: stdev(series[n]) for n in names}
    corrs = {a: {b: round(correlation(series[a], series[b]), 3) for b in names} for a in names}

    # Group strategies correlated above 0.7: they share one slot.
    groups, assigned = [], set()
    for n in names:
        if n in assigned:
            continue
        group = [n]
        assigned.add(n)
        for m in names:
            if m not in assigned and correlation(series[n], series[m]) > 0.7:
                group.append(m)
                assigned.add(m)
        groups.append(group)

    def group_vol(group):
        combined = [mean([series[n][i] for n in group]) for i in range(len(rows))]
        return stdev(combined) or 1e-9

    cap = args.cap_pct / 100.0
    weights = {tuple(g): 1.0 / group_vol(g) for g in groups}
    total = sum(weights.values())
    weights = {g: w / total for g, w in weights.items()}
    # Cap and redistribute until stable.
    for _ in range(20):
        over = {g: w for g, w in weights.items() if w > cap}
        if not over:
            break
        excess = sum(w - cap for w in over.values())
        for g in over:
            weights[g] = cap
        under = [g for g, w in weights.items() if w < cap]
        if not under or excess <= 0:
            break
        base = sum(weights[g] for g in under)
        for g in under:
            weights[g] += excess * (weights[g] / base if base else 1.0 / len(under))

    allocation = {}
    for group, group_weight in weights.items():
        inv = {n: 1.0 / (vols[n] or 1e-9) for n in group}
        inv_total = sum(inv.values())
        for n in group:
            allocation[n] = round(group_weight * inv[n] / inv_total * args.regime_size, 4)
    invested = sum(allocation.values())
    return emit({
        "allocation": allocation,
        "cash": round(1.0 - invested, 4),
        "groups_sharing_a_slot": [list(g) for g in groups if len(g) > 1],
        "correlations": corrs,
        "cap_pct": args.cap_pct,
        "regime_size": args.regime_size,
    })


# ---------------------------------------------------------------- guard / paper

def load_config(project):
    path = os.path.join(project, "config.json")
    config = dict(DEFAULT_CONFIG)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            config.update(json.load(fh))
    return config


def existing_fill(project, order_id):
    path = os.path.join(project, "reports", "fills.csv")
    if not os.path.exists(path):
        return None
    for row in read_rows(path):
        if row.get("order_id") == order_id:
            return row
    return None


def guard_checks(project, config, order, now=None):
    checks = []

    def check(name, ok, detail):
        checks.append({"check": name, "pass": bool(ok), "detail": detail})
        return ok

    check("paper_mode", config.get("mode") == "paper",
          f"mode is {config.get('mode')}; v1 refuses live")
    check("kill_switch_absent", not os.path.exists(os.path.join(project, "KILL")),
          "KILL file present stops all orders")
    entry, stop = float(order["entry"]), float(order["stop"]) if order.get("stop") else None
    check("stop_attached", stop is not None and stop != entry,
          "every order needs a stop away from entry")
    distance = abs(entry - stop) if stop is not None else 0.0

    peak = float(config.get("account_peak") or config["account_size"])
    current = float(config.get("account_current") or config["account_size"])
    drawdown_pct = max(0.0, (peak - current) / peak * 100) if peak else 0.0
    scale = 1.0
    if drawdown_pct >= float(config["drawdown_stop_pct"]):
        scale = 0.0
    elif drawdown_pct >= 10:
        scale = 0.25
    elif drawdown_pct >= 5:
        scale = 0.5
    check("drawdown_limit", scale > 0,
          f"drawdown {drawdown_pct:.2f}% from peak, size scale {scale}")

    risk_budget = float(config["account_size"]) * float(config["risk_per_trade_pct"]) / 100.0 * scale
    quantity = float(order["quantity"]) if order.get("quantity") else (
        risk_budget / distance if distance else 0.0)
    risk_amount = quantity * distance
    check("risk_per_trade", distance > 0 and risk_amount <= risk_budget + 1e-9,
          f"risk {risk_amount:.2f} vs budget {risk_budget:.2f} "
          f"({config['risk_per_trade_pct']}% of account, scale {scale})")
    check("daily_loss_limit",
          float(config.get("daily_loss_pct", 0)) < float(config["daily_loss_limit_pct"]),
          f"day loss {config.get('daily_loss_pct', 0)}% vs limit {config['daily_loss_limit_pct']}%")
    open_risk_after = float(config.get("open_risk_pct", 0)) + (
        risk_amount / float(config["account_size"]) * 100 if config["account_size"] else 0)
    check("total_open_risk", open_risk_after <= float(config["max_open_risk_pct"]) + 1e-9,
          f"open risk after order {open_risk_after:.2f}% vs limit {config['max_open_risk_pct']}%")

    now = now or datetime.now(timezone.utc)
    try:
        age_hours = (now - parse_ts(order["price_timestamp"])).total_seconds() / 3600.0
        fresh = 0 <= age_hours <= float(config["max_price_age_hours"])
        detail = f"price age {age_hours:.2f}h vs limit {config['max_price_age_hours']}h"
    except (KeyError, ValueError):
        fresh, detail = False, "missing or unparseable price_timestamp"
    check("price_fresh", fresh, detail)

    allowlist = config.get("allowlist") or []
    check("allowlist", not allowlist or order.get("symbol") in allowlist,
          f"symbol {order.get('symbol')} vs allowlist {allowlist or 'open'}")
    check("no_duplicate_order", existing_fill(project, order.get("order_id", "")) is None,
          f"order_id {order.get('order_id')} not already filled")

    passed = all(c["pass"] for c in checks)
    return passed, checks, quantity, risk_amount


def load_order(args):
    if args.order_json:
        return json.loads(args.order_json)
    with open(args.order, encoding="utf-8") as fh:
        return json.load(fh)


def cmd_guard(args):
    config = load_config(args.project)
    order = load_order(args)
    now = parse_ts(args.now) if args.now else None
    passed, checks, quantity, risk_amount = guard_checks(args.project, config, order, now)
    return emit({
        "verdict": "PASS" if passed else "BLOCKED",
        "quantity": round(quantity, 6),
        "risk_amount": round(risk_amount, 2),
        "checks": checks,
    }, 0 if passed else 2)


def cmd_paper_order(args):
    config = load_config(args.project)
    order = load_order(args)
    prior = existing_fill(args.project, order.get("order_id", ""))
    if prior is not None:
        return emit({"status": "duplicate_no_new_fill", "fill": prior})
    now = parse_ts(args.now) if args.now else None
    passed, checks, quantity, risk_amount = guard_checks(args.project, config, order, now)
    if not passed:
        return emit({"status": "blocked_by_guard", "checks": checks}, 2)
    fee = quantity * float(order["entry"]) * float(config["fee_bps_per_side"]) / 10000.0
    fill = {
        "order_id": order["order_id"],
        "timestamp": (now or datetime.now(timezone.utc)).isoformat(),
        "symbol": order.get("symbol", ""),
        "side": order.get("side", "buy"),
        "quantity": round(quantity, 6),
        "planned_price": order["entry"],
        "fill_price": order["entry"],
        "fee": round(fee, 4),
        "strategy": order.get("strategy", ""),
    }
    path = os.path.join(args.project, "reports", "fills.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fill.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(fill)
    return emit({"status": "paper_fill_recorded", "fill": fill,
                 "risk_amount": round(risk_amount, 2)})


# ---------------------------------------------------------------- auditor / brief

def cmd_auditor(args):
    rows = read_rows(args.paper_returns)
    returns = [float(r["return"]) for r in rows]
    if not returns:
        return emit({"error": "no paper returns"}, 2)
    n = len(returns)
    gap = (mean(returns) - args.test_mean_daily) / args.daily_vol * math.sqrt(n) \
        if args.daily_vol else 0.0
    return emit({
        "paper_days": n,
        "paper_total_return": round(total_return(returns), 4),
        "paper_mean_daily": round(mean(returns), 6),
        "test_mean_daily": args.test_mean_daily,
        "gap_score": round(gap, 3),
        "action": "step_down_one_level" if gap < -2 else "hold_level",
        "note": "Moving up a level always needs explicit user approval; moving down is automatic.",
    })


def count_csv_rows(path):
    if not os.path.exists(path):
        return 0
    return max(0, len(read_rows(path)))


def cmd_brief(args):
    config = load_config(args.project)
    trials = count_csv_rows(os.path.join(args.project, "reports", "trials.csv"))
    fills = count_csv_rows(os.path.join(args.project, "reports", "fills.csv"))
    kill = os.path.exists(os.path.join(args.project, "KILL"))
    lines = [
        "# Trading desk brief",
        "",
        f"- Mode: {config.get('mode')} (paper only in v1)",
        f"- Market: {config.get('market') or 'not chosen yet'}",
        f"- Timeframe: {config.get('timeframe')}",
        f"- Paper account: {config.get('account_size')}",
        f"- Trials logged (including failures): {trials}",
        f"- Paper fills recorded: {fills}",
        f"- Kill switch: {'ACTIVE - all orders blocked' if kill else 'off'}",
        "",
        "## One question for the user",
        "",
        "What is the next gate you want to approve, change or stop?",
        "",
    ]
    path = os.path.join(args.project, "reports", "brief.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return emit({"brief": path, "trials": trials, "fills": fills, "kill_switch": kill})


# ---------------------------------------------------------------- main

def nonnegative_cost(value):
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        raise argparse.ArgumentTypeError("cost must be a finite non-negative number")
    return cost


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init"); p.add_argument("--project", required=True); p.set_defaults(fn=cmd_init)

    p = sub.add_parser("check-data")
    p.add_argument("csv"); p.add_argument("--second"); p.add_argument("--tolerance-pct", type=float, default=0.5)
    p.set_defaults(fn=cmd_check_data)

    p = sub.add_parser("regime")
    p.add_argument("csv"); p.add_argument("--symbol")
    p.add_argument("--target-vol", type=float, default=0.15)
    p.add_argument("--periods-per-year", type=int, default=365)
    p.set_defaults(fn=cmd_regime)

    p = sub.add_parser("backtest")
    p.add_argument("csv"); p.add_argument("--symbol")
    p.add_argument("--strategy", choices=["trend", "reversal"], default="trend")
    p.add_argument("--fast", type=int, default=20); p.add_argument("--slow", type=int, default=100)
    p.add_argument("--dip-pct", type=float, default=5.0); p.add_argument("--hold-days", type=int, default=5)
    p.add_argument("--fee-bps", type=nonnegative_cost, default=10); p.add_argument("--slippage-bps", type=nonnegative_cost, default=5)
    p.add_argument("--train-days", type=int, default=365); p.add_argument("--check-days", type=int, default=90)
    p.add_argument("--gap-days", type=int, default=5)
    p.add_argument("--periods-per-year", type=int, default=365)
    p.add_argument("--log-trial")
    p.set_defaults(fn=cmd_backtest)

    p = sub.add_parser("judge")
    p.add_argument("--t-stat", type=float, required=True); p.add_argument("--trials", type=int, required=True)
    p.add_argument("--sharpe", type=float, required=True); p.add_argument("--buyhold-sharpe", type=float, required=True)
    p.add_argument("--trades", type=int, required=True); p.add_argument("--min-trades", type=int, default=100)
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("allocate")
    p.add_argument("csv"); p.add_argument("--cap-pct", type=float, default=35)
    p.add_argument("--regime-size", type=float, default=1.0)
    p.set_defaults(fn=cmd_allocate)

    for name, fn in [("guard", cmd_guard), ("paper-order", cmd_paper_order)]:
        p = sub.add_parser(name)
        p.add_argument("--project", required=True)
        p.add_argument("--order"); p.add_argument("--order-json"); p.add_argument("--now")
        p.set_defaults(fn=fn)

    p = sub.add_parser("auditor")
    p.add_argument("--paper-returns", required=True)
    p.add_argument("--test-mean-daily", type=float, required=True)
    p.add_argument("--daily-vol", type=float, required=True)
    p.set_defaults(fn=cmd_auditor)

    p = sub.add_parser("brief"); p.add_argument("--project", required=True); p.set_defaults(fn=cmd_brief)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
