# Portfolio Optimiser

A plain-English guide to how portfolios are built here: what the optimiser is asked to do, why
limiting the number of holdings makes the problem hard, and how the formulation keeps it solvable.
The risk inputs are described in [RISK_MODEL.md](RISK_MODEL.md).

[`optimize_portfolio.py`](../optimize_portfolio.py) in this repo is an earlier snapshot. It covers
the objectives and constraints below; the selection cones (§3) and the minimum trade size (§4) were
added later in the private version, as was the minimise-turnover objective (§6).

---

## 1. The job in one sentence

Pick the portfolio weights with the **highest total alpha score** (Σ weight × alpha z-score) that
still obey every risk and diversification rule.

```mermaid
flowchart LR
    A["Alpha scores (blended models)"] --> O(("Optimiser"))
    R["Barra risk model: how stocks move together"] --> O
    B["Benchmark weights"] --> O
    S["Strategy rules"] --> O
    O --> T["Target weights, checked against every rule"]
```

Alpha says *what we like*. The risk model says *how much that costs in risk*. The rules say
*how far from the benchmark we may stray*. The optimiser balances all three.

---

## 2. What the optimiser is allowed to choose

Two kinds of decision, and they behave very differently:

| Decision | Example | Kind | Difficulty |
|---|---|---|---|
| How much of each stock | NVDA's weight | **Continuous** (any number) | Easy |
| Whether to hold a stock at all | Hold between the min and max name count, each above the minimum holding | **Yes/no** (binary) | Hard |
| Whether to trade a stock this time | Trade nothing, or at least the minimum trade | **Yes/no** (binary) | Hard |

**The easy part.** With only continuous choices the problem is *convex*: think of a smooth
bowl with one lowest point. The solver adjusts all weights together, slides downhill and
confirms it reached the bottom (to a tiny numerical tolerance). This is quick even with
~1,000 stocks.

**The hard part.** "Hold a few dozen names out of hundreds" is a choice among an astronomical number
of combinations, and each yes/no switch splits the problem in two. That makes it a
**mixed-integer programme (MIP)**, which is why we need MOSEK (a commercial solver that
handles both kinds of decision); CLARABEL (free) only handles the easy part.

---

## 3. How MOSEK solves the hard part (branch and bound)

MOSEK doesn't try every combination; it rules out whole groups of them at once:

1. **Relax.** Pretend each yes/no can be any fraction (hold "0.3 of a name"). That is an easy
   problem. Its answer is a **bound**: no real portfolio can score higher.
2. **Branch.** Pick a name that came out fractional. Make two sub-problems: *must hold* and
   *must not hold*. Solve each relaxed problem again; each gets its own bound.
3. **Keep the best real answer.** Whenever a branch ends with every switch a clean 0 or 1,
   that is a real portfolio: the **incumbent**. Keep the best one.
4. **Prune.** Any branch whose bound is already below the incumbent can't win. Drop it.
5. **Stop** when the incumbent is within a small **gap** of the best bound among the
   branches still open.

Illustrative numbers:

```
                    Relaxed: bound 1.52  (fractional names)
                   /                                \
         hold AAPL                                 skip AAPL
        bound 1.50                                 bound 1.47
        /         \                                ✂ pruned: can't beat 1.49
   hold MSFT    skip MSFT
   bound 1.50   real portfolio 1.49  ← incumbent
   (still open)
```

**The gap** = (best open bound − incumbent) ÷ |incumbent| (the divisor is floored just above
zero). Above, it is (1.50 − 1.49) ÷ 1.49
≈ 0.67%, so MOSEK keeps searching the *hold MSFT* branch. A run is accepted only
once the gap is below a strict limit: "no portfolio can beat this one by more than that". That
certificate is what makes the answer trustworthy, not just "the solver stopped".

### Why the formulation matters as much as the solver

Branch and bound is fast when the relaxed bound is close to reality, because more branches
get pruned early. Three tricks tighten it without changing which real portfolios are allowed:

- **Tight "if held" limits.** "Weight ≤ switch × cap" uses the stock's real cap (its benchmark
  weight plus the stock band), not 100%. A fractional switch then buys far less fake room.
- **Risk-aware selection (perspective cones).** Without them, the relaxation can cheat: it
  spreads weight over many names with each switch only part-on, so it "holds" more names
  than allowed and diversifies away stock-specific risk too cheaply. The perspective term
  divides each name's own risk by its switch value, so a half-on switch doubles that risk.
  At a clean 0 or 1 it equals the normal risk, so no real portfolio changes; the relaxation
  just stops cheating.
- **Group head-counts.** For example, if a sector must hold 5% and each of its stocks can
  hold at most 2%, the solver is told up front that it needs at least three of them.

---

## 4. Avoiding tiny trades

Each order costs a fixed fee, so a very small trade loses a large share of its value. The rule
"trade nothing, or at least the minimum" needs two more yes/no switches per stock (*buy?* and
*sell?*) on top of *hold?*. Put together, the relaxed bound stays loose, almost nothing gets pruned,
and the solver may not find even one valid portfolio in time.

The fix is to split the decision:

```mermaid
flowchart LR
    A["Stage 1: which names?<br/>every rule except the minimum trade"] --> B["Freeze the names"]
    B --> C["Stage 2: which trades?<br/>every rule plus the minimum trade"]
```

Stage 2 is a much smaller search. The cost is that it cannot swap names: if the best answer with a
minimum trade would hold a different set, it is missed. That trade-off is accepted knowingly.

---

## 5. After the solve

1. **Polish.** Integer answers carry small rounding errors. Freeze every yes/no switch and re-solve
   the easy continuous problem to tight tolerances.
2. **Validate.** Check the exact final weights against every original rule.
3. **Accept or fail.** A failed run keeps the old target. No rule is ever relaxed to get an answer.

Backtests share the alpha, risk and active-weight rules but simplify the rest. The minimum trade size
is left out of the solve, and a solver without yes/no switches (such as CLARABEL, used for the Core
Active page) also drops the limits on the number and minimum size of holdings. If a month is
infeasible, the turnover limit may rise in fixed steps up to a cap; risk limits never move.

---

## 6. Objectives

| Objective | Plain English | Typical use |
|---|---|---|
| Maximise alpha | Most alpha score within the risk and active-weight limits | Benchmark-relative books |
| Maximise Sharpe | Highest alpha score per unit of total volatility (Charnes-Cooper: solve for `y = w/σ`, then rescale) | Absolute-return books |
| Minimise variance | Lowest risk, ignoring alpha | Capital preservation |
| Minimise turnover | Least trading that brings a book back within its limits | Sizing a rebalance |

---

## 7. Design choices

- **One risk model.** Every investable name needs factor-model coverage; nothing is filled in silently.
- **Excluded names stay in the benchmark.** They get zero weight, but their underweight still counts
  as risk. Dropping them would quietly rescale the benchmark.
- **Fractional weights, not whole shares.** Whole-share sizing added an integer variable for every
  stock and stalled the solver. Order quantities are worked out afterwards.
- **Never relax a rule to get an answer.**
