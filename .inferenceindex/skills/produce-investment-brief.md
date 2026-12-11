# Produce an investment brief for a public stock

Use when a user asks whether to invest in a specific publicly traded US stock, identified by ticker or company name.

Gather market data, fundamentals, peer comparison, and risk metrics for the stock, then produce a structured investment brief with a recommendation and a position-sizing hint. Every number in the brief must come from a tool result; do not invent numbers.

## Steps

1. Extract the ticker symbol from the request. If the request names a company (e.g., "Apple"), convert it to its US exchange ticker (e.g., "AAPL"). If the request already gives a ticker, use it as-is. US equities only; if the request names crypto, an ETF, a mutual fund, an ADR, or an OTC security, stop and reply with a short note explaining the scope limit.
2. Call get_market_data with the extracted ticker to retrieve current price, trailing and forward P/E, beta, 52-week range, sector, industry, and recent prices.
3. Call get_financial_summary with the ticker to retrieve revenue, net income, gross and operating margins, cash, debt, D/E, and current ratio.
4. Call compare_peers with the ticker to retrieve 3 to 5 peer tickers with their price, P/E, revenue, and margin.
5. Call calculate_risk_metrics with the ticker to retrieve annualized volatility, Sharpe ratio (risk-free rate 5%), max drawdown over the trailing year, beta vs SPY, composite risk score (0-100), and risk tier.
6. Write a structured investment brief with these sections: Executive Summary (2 sentences), Key Findings (bullet list, every bullet grounded in a specific number from steps 2-5), Risk Assessment (interpretation of the risk metrics), Recommendation (one of Hold, Selective Add, Buy, Sell, with a stated confidence of Low, Medium, or High and a 12-18 month horizon), Position-Sizing Guidance (computed as: max exposure = (risk_score / 100) * 20%, rounded to the nearest 1% of a diversified portfolio). Do not restate the raw tool JSON; write prose that cites the numbers.
