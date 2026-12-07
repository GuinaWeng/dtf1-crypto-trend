Crypto trend following and Bitcoin timing with Qwen

Should a hedge fund use trend following to invest in cryptocurrencies? We compare trading rules, portfolio weights and transaction costs across ten cryptocurrencies. A separate experiment asks whether Qwen can improve Bitcoin market timing.

Recommendation. Continue testing the buffered momentum strategy before committing capital. It lost 2.78% over the 534-day test period, compared with a 22.38% loss for Bitcoin buy-and-hold. Its maximum drawdown of 44.35% remains a material risk.

Reproduce the portfolio results
Run these commands from the project root using the supplied CSV files. The two scripts work offline with NumPy and pandas. The tested environment used Python 3.14.7, NumPy 2.5.4 and pandas 3.1.0.

python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.4 pandas==3.1.0
python final_test_evaluation.py
python validate_choices.py
On Windows, create the environment with py -m venv .venv and activate it in PowerShell with .venv\Scripts\Activate.ps1. If you already have a working environment, run only the last two commands.

Script	Required inputs	Where to look
final_test_evaluation.py
data/crypto_prices.csv, results/temporal_split/btc_test.csv	results/final_test/final_test_performance.csv and daily returns, turnover and quality checks
validate_choices.py
data/crypto_prices.csv, data/crypto_volume.csv, results/temporal_split/btc_validation.csv	Four CSV files in results/choice_checks/
Rerunning the scripts replaces their generated CSVs. Keep the supplied price history and date splits unchanged when reproducing the presentation. Downloading fresh market data can change the sample.

Version check. The presentation uses the version of final_test_evaluation.py that defines one_way_turnover() and simulate_portfolio(). It accounts for price-driven changes in holdings between trades. A version using apply_turnover_buffer() on target weights alone will produce different results. The portfolio run should reproduce the six non-LLM rows below, even when optional Qwen predictions are absent.

Strategy and data
The candidate universe contains ADA, BNB, BTC, DOGE, ETH, LINK, LTC, SOL, TRX and XRP. Yahoo Finance supplies crypto prices, trading volume and traditional market series. FRED supplies macroeconomic series. BTC history starts in 2017. The ten-coin simulation starts in May 2020 after all assets have enough history.

Select assets. A coin qualifies when its closing price exceeds its price 30 days earlier.
Size positions. Compare equal weights with weights proportional to the inverse of each eligible coin’s 30-day return volatility. The target is entirely cash if no coin qualifies.
Rebalance. For the buffered strategy, compare target weights with actual holdings after price movements. Trade only when one-way turnover reaches 15%. Monthly rebalancing is a separate strategy.
Deduct costs. One-way turnover is half the sum of absolute weight changes across all coins and cash. Each unit of turnover costs 10 basis points. For example, 15% turnover costs 0.015% of portfolio value.
Signals use information through the prior close. The simulation uses daily close-to-close returns and does not model next-day opening fills, slippage or market impact. Annualization uses 365 days. Sharpe ratios assume a zero risk-free rate.

Final test results
12 May 2025 to 27 October 2026 · 534 daily observations. Returns are cumulative and net of modeled fees. Turnover is annualized. The buy-and-hold portfolios carry their historical positions into the test window, so the ten-coin benchmark can enter the window with unequal weights.

Portfolio	Total return	Sharpe	Maximum drawdown	Turnover
Bitcoin buy-and-hold	−22.38%	−0.220	−53.06%	0.00×
Ten coins, initially equal-weighted, buy-and-hold	−38.77%	−0.273	−68.28%	0.00×
Equal-weight momentum, daily	−11.71%	0.025	−50.72%	64.19×
Equal-weight momentum, monthly	−18.87%	−0.115	−50.14%	7.23×
Inverse-volatility momentum, monthly	−11.64%	−0.039	−45.35%	7.00×
Inverse-volatility momentum, 15% buffer	−2.78%	0.145	−44.35%	54.96×
The buffer improved returns relative to monthly inverse-volatility rebalancing in this period, but required nearly eight times as much turnover. That makes execution costs important to the investment decision.

Sensitivity checks
validate_choices.py scores only the 527 validation days from 25 November 2023 to 4 May 2025. Earlier prices initialize holdings. These checks were added after the original analysis and cannot establish how the team originally selected ten coins or the 15% threshold.

Output in results/choice_checks/	What it measures
buffers.csv	Seven thresholds from 0% to 30% in five-percentage-point steps, holding the ten-coin universe fixed
volume_rank.csv	Median positive daily volume within the ten coins from 10 April 2020 to 17 November 2023
all_five_coin_baskets.csv	All 252 five-coin subsets at the same 15% buffer
asset_summary.csv	Full universe, five highest-volume coins and the median of each metric across the 252 subsets
At 15%, the ten-coin strategy held 5.24 coins on average. Of the 252 five-coin baskets, 146 achieved a higher validation Sharpe ratio. The 15% buffer produced a Sharpe ratio of 0.633, compared with 0.555 at 0% and 0.723 at 30%. These comparisons give no basis for claiming that ten coins or a 15% buffer is optimal. The baskets overlap and the fixed universe may introduce survivorship bias.

Separate Qwen experiment
Qwen2.5:3B runs locally through Ollama. It classifies Bitcoin’s next seven-day return using seven price-derived features. The labels are bullish above +1%, bearish below −1% and neutral otherwise. The model adjusts BTC exposure only. It does not select the ten-coin portfolio.

BTC split	Dates	Rows
Training	31 Jan 2017 – 17 Nov 2023	2,482
Validation	25 Nov 2023 – 4 May 2025	527
Test	12 May 2025 – 27 Oct 2026	534
Seven-day gaps separate the splits to reduce overlap in forward labels. Prompt C was selected on validation. Some baseline results had already been reviewed, which limits claims of a fully untouched test.

For the broader workflow, install the dependencies in requirements.txt and follow the Code Execution Guide. The guide covers data preparation, model training and prompt experiments. The two commands in the portfolio quick start do not generate Qwen predictions.

To include the six LLM portfolios in the final evaluation, place Prompt_A_test_results.csv, Prompt_B_test_results.csv and Prompt_C_test_results.csv under results/final_test/ and rerun python final_test_evaluation.py. Each file needs dated predictions for the 534 test dates. The script skips missing or invalid files. The 527-day validation predictions cannot substitute for test predictions.

The presentation reports negative Sharpe ratios for all six LLM portfolios. Reproducing that finding requires the corresponding test prediction files.

