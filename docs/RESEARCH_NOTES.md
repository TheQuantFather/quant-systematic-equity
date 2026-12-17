# Research notes

Short write-ups of ideas that were tested on the platform, including the ones that were rejected.
Each note gives the question, the method, the result and the decision.

---

## Macro risk overlay: tested and rejected (November 2026)

**Question.** The risk model explains stock returns through the market, industries, beta and
style factors. Does it miss risk from macro moves (interest rates, oil, inflation, credit, the
dollar, volatility)? If it does, adding a macro layer would forecast portfolio risk better.

**Method.**
- Seven daily market series: 10-year Treasury yield, the 2s10s curve, 10-year breakeven
  inflation, the BAA credit spread, WTI oil, the broad dollar index and VIX.
- For each stock, its sensitivity to each series was measured on the part of its return the risk
  model does *not* explain, over the trailing year. A stock's estimate was shrunk towards the
  average, more strongly the noisier it was.
- To avoid look-ahead, each estimate stopped 10 days before the forecast date, because some
  daily series are published with a lag of up to about 10 days.
- Two versions were tested against the risk model alone: one with rates and oil only, one
  with all seven series. Each forecast was scored on the daily returns up to the next forecast
  date (a month apart early on, then a week), giving 76 non-overlapping periods from May 2022
  to November 2026. The quarter of periods with the biggest rate or oil moves was also
  scored on its own.
- Test portfolios were built only from information available on each forecast date: the
  60 highest-scoring stocks against the benchmark, random 60-stock portfolios, the
  benchmark itself, and deliberately macro-tilted long/short portfolios.

**Result.**
- **Some macro structure is left over.** Rate and oil sensitivities measured in the past do
  predict later co-movement in the unexplained returns. That link is statistically strong, but
  small: macro explains about 3.5% of the unexplained part of daily returns, against 0.7% for a
  shuffled placebo.
- **It does not matter for realistic portfolios.** For the top-60, random and benchmark
  portfolios, the risk model alone already forecast volatility to within about 3–6% of what was
  realised. The macro layer moved that by under 1 percentage point, even in the big rate and
  oil periods.
- **It only helps portfolios built to bet on macro.** For long/short portfolios sorted on rate
  or oil sensitivity, the risk model alone under-forecast volatility by a third or more, and the
  overlay closed much of that gap.

| Realised vs forecast volatility, all periods (0% = perfect) | Risk model alone | + rates and oil | + all seven series |
|---|---|---|---|
| Top 60 stocks by score, vs benchmark | −3% | −3% | −3% |
| Random 60 stocks, vs benchmark | −3% | −3% | −3% |
| Benchmark | +6% | +6% | +5% |
| Long/short sorted on rate sensitivity | +66% | +40% | +36% |
| Long/short sorted on oil sensitivity | +36% | +6% | +13% |

**Decision.** Not adopted. It adds estimation and upkeep but does not improve risk forecasts
for the portfolios this system builds. It is worth revisiting only if a strategy takes
deliberate rate or commodity bets.

**Data finding.** The audit also found that the monthly macro series stored for display
(CPI inflation, payrolls, unemployment) are dated on the first day of the month they describe.
That is 5–7 weeks before they are released, and the values are later revisions, not the
first-published figures. Used as signals, they would leak the future into a backtest. They
were kept out of this study and are flagged as display-only.
