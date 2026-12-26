# Spot Asset Class Strategies (Enhanced v241)

**Focus**: Capital preservation with moderate multi-horizon multi-factor trend and mean-reversion exposure, regime-aware. Incorporates StochRSI, VWAP proxy, and CMF proxy for better confluence and flow confirmation.

## Primary Approaches
1. **Multi-Horizon Multi-Factor Trend Following**
   - EMA crossovers across short (12/26), mid (26/50) and longer (50/100) horizons with alignment scoring.
   - MACD histogram + StochRSI confirmation, Bollinger position, ADX-proxy strength, VWAP alignment, CMF positive flow.
   - Volume confirmation and ATR-based volatility filter.
   - Regime detection: only full size in confirmed trending regimes with horizon + indicator + flow alignment and above-VWAP.
   - Size scaled by volatility, confidence, confluence, and horizon score.

2. **Mean Reversion**
   - RSI extremes (<28 / >72) + StochRSI extremes + Bollinger band touch only in ranging regimes (low EMA spread, low ADX).
   - Smaller size than trend trades; multi-factor confirmation and low volatility preference.

3. **DCA / Accumulation**
   - Time- or volatility-based regular buys for long-term holdings.
   - Hard max allocation per asset; pause on high anomaly.

## Risk Controls
- Max position: 2.5% of equity per asset (stricter on high vol/anomaly).
- Daily loss limit triggers kill switch.
- Volume, liquidity, flow, and regime filters.
- Multi-horizon + multi-factor confluence required for larger sizes.
- Anomaly score gating (reject >0.58, reduce >0.35).

## Notes
Simplest entry point. Start here for paper trading. Strategies are educational proxies only.
