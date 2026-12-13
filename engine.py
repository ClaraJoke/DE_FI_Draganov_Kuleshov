"""Research backtest with HyperliquidEntity. Run from any directory."""

import numpy as np
import pandas as pd
from model import forecast
from fractal.core.entities.protocols.hyperliquid import HyperliquidEntity, HyperliquidGlobalState

CAPITAL = 10_000
SPOT_FEE, PERP_FEE = 0.0007, 0.00045
SLIP, FIXED = 0.0002, 0.5  # per leg proportional slip; fixed USDC per two-leg operation


def target_at(grid, b, horizon):
    table = grid[grid.hours == horizon]
    return np.interp(b, table.basis, table.alpha)


def simulate(test, policy, alpha0, model, grid, max_leverage=25, schedule=None, tier_limit=np.inf, *, high=False, immediate=False, stress=None, leverage_target=None, hold=168, economic=False):
    theta = 1 / (2 * max_leverage)
    schedule = {} if schedule is None else schedule
    contract = HyperliquidEntity(max_leverage=max_leverage, trading_fee=PERP_FEE + SLIP)
    stress = stress or {}
    stress_pair = None
    grid_arrays = {}
    def bounds(b):
        lo = float(np.interp(b,*grid_arrays[3]))
        tgt = max(float(np.interp(b,*grid_arrays[24])),lo)
        if stress_pair is not None:
            def required(r):
                w = (1+b)*((1+theta)*(1+r)-1)
                return w/(1+w)
            lo = max(lo,required(stress_pair[0]))
            tgt = max(tgt,required(stress_pair[1]),lo)
        if leverage_target is not None:
            # Target short leverage L = short notional / margin. A 1.5 L
            # trigger permits drift between trades; it is not a hard intrahour cap.
            if not 0 < leverage_target <= max_leverage / 1.5:
                raise ValueError("Invalid leverage target")
            lo=max(lo,(1+b)/(1+b+1.5*leverage_target))
            tgt=max(tgt,(1+b)/(1+b+leverage_target),lo)
        return lo,tgt
    hedge = 1 / (1 + model["mean"]) if policy == "seminar" else 1.0
    cash, q = CAPITAL, 0.0
    previous = None
    pending, reason = alpha0, "entry"
    stopped = False
    rows = []
    def cache_grid():
        for horizon in (3,24):
            tab=grid.loc[grid.hours==horizon].sort_values("basis")
            grid_arrays[horizon]=(tab.basis.to_numpy(),tab.alpha.to_numpy())
    cache_grid()
    for tick in test.itertuples():
        time = tick.Index
        if time in schedule:
            model, grid = schedule[time]
            cache_grid()
        if time in stress:
            stress_pair = stress[time]
        p, f = tick.spot, tick.perp
        if abs(contract.size) * f >= tier_limit:
            raise RuntimeError("Position crossed first margin tier; tiered engine required")
        # Detect a crossing between consecutive closes before settling this hour's
        # funding. Linear synchronous interpolation is an execution assumption,
        # not an observation of the intrahour mark or an anticipatory signal.
        crossed = False
        if previous is not None and contract.size < 0:
            short = -contract.size
            barrier = (previous.perp + old_margin / short) / (1 + theta)
            peak = max(f,tick.perp_high) if high else f
            if peak >= barrier and peak > previous.perp:
                if high:
                    # Synchronous spot is unobserved: constant previous basis proxy, bounded by observed range.
                    p = np.clip(previous.spot * barrier / previous.perp,tick.spot_low,tick.spot_high)
                else:
                    frac = np.clip((barrier - previous.perp) / (f - previous.perp), 0., 1.)
                    p = previous.spot + frac * (p - previous.spot)
                f = barrier * (1 + 1e-10)  # numerical tolerance for entity check
                crossed = True
        effective_rate = 0.0 if crossed else tick.rate
        b = f / p - 1
        funding = (
            -contract.size * p * effective_rate
        )  # UETH spot proxies the oracle in the dollar payment.
        basis_pnl = (
            0
            if previous is None
            else q * (p - previous.spot) + contract.size * (f - previous.perp)
        )
        contract.update_state(
            HyperliquidGlobalState(mark_price=f, funding_rate=effective_rate * p / f)
        )
        if crossed and contract.size != 0:
            raise RuntimeError("Entity did not liquidate at modeled barrier; check installed version")
        lost = 0.0
        if q and contract.size == 0:
            lost = old_margin + funding - q * hedge * (f - previous.perp)
            if lost < -1e-6:
                raise RuntimeError(f"Negative liquidation residual at {time}; unresolved gap/funding deficit")
            stopped, pending, reason = True, 1.0, "liquidation"
        if time == test.index[-1] and q and not stopped:
            pending, reason = 1.0, "final"
        equity = cash + q * p + contract.balance
        if immediate and policy in ("dynamic", "rolling") and not stopped and q > 0 and time != test.index[-1]:
            lo,tgt = bounds(b)
            # Defensive signal executes at this observed close, before the next hour.
            if contract.balance / equity < lo:
                pending,reason = tgt,"lower"
        if (stress_pair is not None or leverage_target is not None) and pending is not None and reason == "entry":
            pending = max(pending,bounds(b)[1])
        fees = slip = volume = fixed = 0.0
        action = ""
        if pending is not None:
            # Guard execution against the actual fill-price initial margin.
            if pending < 1.0:
                w_min = hedge * f / (max_leverage * p)
                pending = max(pending, (w_min / (1 + w_min)) + 1e-8)
            if equity <= FIXED:
                raise RuntimeError(f"Insufficient equity to execute at {time}")
            action = reason
            # Solve q_new*p = (1-alpha)*(equity - costs), including this trade.
            fraction = 1 - pending
            sign = np.sign(fraction * (equity - FIXED) - q * p)
            unit_cost = p * (SPOT_FEE + SLIP) + hedge * f * (PERP_FEE + SLIP)
            new_q = (
                fraction
                * (equity - FIXED + sign * q * unit_cost)
                / (p + fraction * sign * unit_cost)
            )
            change = new_q - q
            perp_change = -new_q * hedge - contract.size
            fees = abs(change) * p * SPOT_FEE + abs(perp_change) * f * PERP_FEE
            volume = abs(change) * p + abs(perp_change) * f
            slip, fixed = volume * SLIP, FIXED
            cash -= change * p + abs(change) * p * (SPOT_FEE + SLIP) + fixed
            # Reduce risk before withdrawing margin; fund an increase before opening.
            reducing = abs(-new_q * hedge) < abs(contract.size)
            if reducing:
                contract.action_open_position(perp_change)
            if cash > 0:
                contract.action_deposit(cash)
            elif cash < 0:
                contract.action_withdraw(-cash)
            cash = 0.0
            if not reducing:
                contract.action_open_position(perp_change)
            q = new_q
            pending = None
        equity = cash + q * p + contract.balance
        alpha = contract.balance / equity
        lower,target = bounds(b)
        carry, convergence = forecast(b, model, hold, correct_cap=economic) if not stopped and q > 0 else (0.,0.)
        net_edge = (
            carry + convergence - 2 * ((SPOT_FEE + SLIP) + (1 + b) * (PERP_FEE + SLIP))
        )
        if economic:
            net_edge -= (1 + tick.apy_pct / 100)**(hold / 8760) - 1
        upper = target + 2 * FIXED / (equity * net_edge) if net_edge > 0 else np.inf
        if policy in ("dynamic", "rolling") and q > 0 and not stopped and time != test.index[-1]:
            if (alpha < lower and not immediate) or alpha > upper:
                pending = target
                reason = "lower" if alpha < lower else "upper"
        if abs(contract.size) * f >= tier_limit:
            raise RuntimeError("Trade crossed first margin tier")
        short = abs(contract.size)
        next_barrier = (f + contract.balance / short) / (1 + theta) if short else np.nan
        rows.append(
            (
                time,
                equity,
                alpha,
                lower,
                target,
                upper,
                q,
                action,
                funding,
                basis_pnl,
                fees,
                slip,
                fixed,
                volume,
                lost,
                carry,
                convergence,
                max_leverage, model["sigma"], model["speed"], model["mean"],
                bool(b < grid_arrays[3][0][0] or b > grid_arrays[3][0][-1]),
                contract.balance, contract.leverage, next_barrier,
            )
        )
        previous, old_margin = tick, contract.balance
    log = pd.DataFrame(
        rows,
        columns="time equity alpha lower target upper eth action funding basis_pnl fees slip fixed turnover liquidation_residual expected_funding expected_convergence max_leverage sigma_rolling lambda_rolling mean_rolling basis_outside_grid margin short_leverage next_barrier".split(),
    ).set_index("time")
    net = (
        log.funding
        + log.basis_pnl
        - log.fees
        - log.slip
        - log.fixed
        - log.liquidation_residual
    )
    np.testing.assert_allclose(log.equity, CAPITAL + net.cumsum(), atol=1e-6, rtol=0)
    return log



