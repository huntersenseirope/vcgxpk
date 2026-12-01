# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')

# ===========================================================
# 1. All Range-Based Volatility Estimators
# ===========================================================
class RangeVolatilityEstimators:
    """
    Complete suite of range-based volatility estimators.
    All methods take a DataFrame with columns: Open, High, Low, Close.
    All return annualized volatility (%) unless stated.
    """

    def __init__(self, ohlc_df: pd.DataFrame, trading_days: int = 252):
        """
        Parameters
        ----------
        ohlc_df : DataFrame with Open, High, Low, Close columns
        trading_days : int, trading days per year
        """
        self.df = ohlc_df.copy()
        self.td = trading_days
        self._precompute_log_ratios()

    def _precompute_log_ratios(self):
        """Pre-compute all needed log price ratios."""
        df = self.df

        # Standard log ratios (intraday)
        self.u = np.log(df['High'] / df['Open'])      # High-to-Open
        self.d = np.log(df['Low'] / df['Open'])       # Low-to-Open
        self.c = np.log(df['Close'] / df['Open'])     # Close-to-Open (intraday ret)

        # Overnight (Close-to-Open)
        self.o = np.log(df['Open'] / df['Close'].shift(1)) # overnight return

        # Additional ratios for GK
        self.hl = np.log(df['High'] / df['Low'])      # High-to-Low
        self.co = np.log(df['Close'] / df['Open'])     # Close-to-Open (intraday)

    def close_to_close(self, window: int = 21) -> pd.Series:
        """
        Standard close-to-close HV (benchmark).
        """
        log_ret = np.log(self.df['Close'] / self.df['Close'].shift(1))
        rv = (log_ret ** 2).rolling(window).sum()
        return (np.sqrt(rv * self.td / window) * 100).rename('CC-HV')

    def parkinson(self, window: int = 21) -> pd.Series:
        """
        Parkinson (1980) estimator.
        sigma^2 = (1/4 ln2) * (ln H/L)^2
        """
        pk_var = self.hl**2 / (4 * np.log(2))
        rv = pk_var.rolling(window).mean()
        return (np.sqrt(rv * self.td) * 100).rename('Parkinson')

    def garman_klass(self, window: int = 21) -> pd.Series:
        """
        Garman-Klass (1980) estimator.
        sigma^2 = 0.5*(ln H/L)^2 - (2*ln2 - 1)*(ln C/O)^2
        """
        gk_var = 0.5 * self.hl**2 - (2 * np.log(2) - 1) * self.co**2
        rv = gk_var.rolling(window).mean()
        return (np.sqrt(rv * self.td) * 100).rename('Garman-Klass')

    def rogers_satchell(self, window: int = 21) -> pd.Series:
        """
        Rogers-Satchell (1991) estimator.
        sigma^2 = u*(u-c) + d*(d-c)
        Drift-invariant.
        """
        rs_var = self.u * (self.u - self.c) + self.d * (self.d - self.c)
        rv = rs_var.rolling(window).mean()
        return (np.sqrt(rv * self.td) * 100).rename('Rogers-Satchell')

    def yang_zhang(self, window: int = 21) -> pd.Series:
        """
        Yang-Zhang (2000) estimator minimum variance, drift-invariant, handles overnight gaps.
        sigma^2_YZ = sigma^2_overnight + k*sigma^2_close_open + (1-k)*sigma^2_RS
        """
        n = window

        # Overnight variance (open-to-previous-close)
        o = self.o.dropna()

        # Rolling overnight variance
        o_var = (self.o - self.o.rolling(n).mean())**2
        overnight_var = o_var.rolling(n).sum() / (n - 1)

        # Close-to-open intraday variance
        c_var = (self.c - self.c.rolling(n).mean())**2
        close_var = c_var.rolling(n).sum() / (n - 1)

        # Rogers-Satchell intraday variance
        rs_var = self.u * (self.u - self.c) + self.d * (self.d - self.c)
        rs_mean = rs_var.rolling(n).mean()

        # Optimal combination weight
        k = 0.34 / (1.34 + (n + 1) / (n - 1))

        # Yang-Zhang combined estimate
        yz_var = overnight_var + k * close_var + (1 - k) * rs_mean

        return (np.sqrt(yz_var * self.td) * 100).rename('Yang-Zhang')

    def all_estimators(self, window: int = 21) -> pd.DataFrame:
        """Compute all estimators and return as DataFrame."""
        return pd.DataFrame({
            'CC-HV': self.close_to_close(window),
            'Parkinson': self.parkinson(window),
            'Garman-Klass': self.garman_klass(window),
            'Rogers-Satchell': self.rogers_satchell(window),
            'Yang-Zhang': self.yang_zhang(window),
        })

    def efficiency_summary(self, window: int = 21) -> pd.DataFrame:
        """
        Compare estimator variances to CC as efficiency measure.
        Higher relative_precision = fewer observations needed.
        """
        all_vols = self.all_estimators(window).dropna()

        # Variance of each estimator (proxy for estimation noise)
        variances = all_vols.var()
        cc_var = variances['CC-HV']

        efficiency_df = pd.DataFrame({
            'Estimator': variances.index,
            'Std of Estimates': variances.values ** 0.5,
            'Rel. Efficiency vs CC': cc_var / variances.values,
            'Theoretical Efficiency': [1.0, 4.9, 7.4, 6.2, 14.0]
        }).set_index('Estimator')

        return efficiency_df

# ===========================================================
# 2. Visualization
# ===========================================================
def plot_all_estimators(estimators: RangeVolatilityEstimators, window: int = 21, ticker: str = 'SPY'):
    """Comprehensive visualization of all range-based estimators."""
    all_vols = estimators.all_estimators(window).dropna()

    fig = plt.figure(figsize=(16, 14))
    fig.suptitle(f'Range-Based Volatility Estimators Comparison {ticker} ({window}-day window)',
                 fontsize=13, fontweight='bold', color='#0A3C78')

    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.3)

    colors = {
        'CC-HV': '#808080',
        'Parkinson': '#0A3C78',
        'Garman-Klass': '#146440',
        'Rogers-Satchell': '#B48C1E',
        'Yang-Zhang': '#A01E1E'
    }

    # Plot 1: All estimators time series
    ax1 = fig. add_subplot(gs[0, :])
    for name, col in colors.items():
        lw = 2.5 if name == 'Yang-Zhang' else (1.5 if name == 'CC-HV' else 1.2)
        alpha = 0.9 if name in ['Yang-Zhang', 'CC-HV'] else 0.75
        ls = '--' if name == 'CC-HV' else '-'
        ax1.plot(all_vols.index, all_vols[name],
                 color=col, linewidth=lw, alpha=alpha,
                 linestyle=ls, label=name)
    ax1.set_ylabel('Annualized Volatility (%)')
    ax1.set_title('All Range-Based Estimators (21-day rolling)')
    ax1.legend(loc='upper left', ncol=3, fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Plot 2: Estimator distribution comparison
    ax2 = fig.add_subplot(gs[1, 0])
    for name, col in colors.items():
        ax2.hist(all_vols[name].dropna(), bins=60, alpha=0.4,
                 color=col, label=name, density=True)
    ax2.set_xlabel('Annualized Vol (%)')
    ax2.set_ylabel('Density')
    ax2.set_title('Distribution of Estimator Values')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    # Plot 3: Correlation heatmap (manual)
    ax3 = fig.add_subplot(gs[1, 1])
    corr_matrix = all_vols.corr().values
    estimator_names = list(colors.keys())
    im = ax3.imshow(corr_matrix, cmap='RdYlGn', vmin=0.8, vmax=1.0)
    ax3.set_xticks(range(len(estimator_names)))
    ax3.set_yticks(range(len(estimator_names)))
    ax3.set_xticklabels([n.replace('-', '-\n') for n in estimator_names], fontsize=8, rotation=45)
    ax3.set_yticklabels(estimator_names, fontsize=8)
    for i in range(len(estimator_names)):
        for j in range(len(estimator_names)):
            ax3.text(j, i, f'{corr_matrix[i, j]:.3f}', ha='center', va='center', fontsize=7)
    plt.colorbar(im, ax=ax3)
    ax3.set_title('Estimator Correlation Matrix')

    # Plot 4: YZ - CC difference (additional info from range)
    ax4 = fig.add_subplot(gs[2, 0])
    diff = all_vols['Yang-Zhang'] - all_vols['CC-HV']
    ax4.fill_between(all_vols.index, 0, diff, where=diff > 0, alpha=0.6, color='#A01E1E', label='YZ > CC (range > close)')
    ax4.fill_between(all_vols.index, 0, diff, where=diff <= 0, alpha=0.6, color='#0A3C78', label='YZ < CC')
    ax4.set_ylabel('YZ - CC (pp)')
    ax4.set_title('Extra Information from Range vs Close-to-Close')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)

    # Plot 5: Efficiency summary bar
    ax5 = fig.add_subplot(gs[2, 1])
    eff_df = estimators.efficiency_summary(window)
    empirical_eff = eff_df['Rel. Efficiency vs CC'].values
    theoretical_eff = eff_df['Theoretical Efficiency'].values
    x = np.arange(len(eff_df))
    width = 0.35
    bars1 = ax5.bar(x - width/2, empirical_eff, width, color=[colors[n] for n in eff_df.index], alpha=0.7, label='Empirical')
    bars2 = ax5.bar(x + width/2, theoretical_eff, width, color=[colors[n] for n in eff_df.index], alpha=0.4, edgecolor='black', linewidth=1.5, label='Theoretical (GBM)')
    ax5.set_xticks(x)
    ax5.set_xticklabels([n.replace('-', '-\n') for n in eff_df.index], fontsize=8)
    ax5.set_ylabel('Relative Efficiency vs Close-to-Close')
    ax5.set_title('Estimator Efficiency Comparison')
    ax5.legend()
    ax5.grid(True, alpha=0.3, axis='y')
    ax5.axhline(y=1, color='black', linestyle='--', lw=1)

    plt.tight_layout()
    plt.savefig('range_based_vol_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    return all_vols

# ===========================================================
# 3. Main Execution
# ===========================================================
df_spy = yf.download('SPY', start='2015-01-01', end='2024-12-31', progress=False)

# The yfinance column names
df_spy.columns = ['_'.join(c).strip() if isinstance(c, tuple) else c for c in df_spy.columns]

# Standardize to Open, High, Low, Close
df_ohlc = pd.DataFrame({
    'Open': df_spy.filter(like='Open').iloc[:, 0],
    'High': df_spy.filter(like='High').iloc[:, 0],
    'Low': df_spy.filter(like='Low').iloc[:, 0],
    'Close': df_spy.filter(like='Close').iloc[:, 0],
})

estimators = RangeVolatilityEstimators(df_ohlc)
all_vols = plot_all_estimators(estimators, window=21, ticker='SPY')

# Summary statistics
print("\n" + "=" * 65)
print(" RANGE-BASED ESTIMATOR SUMMARY STATISTICS (SPY, 21-day) ")
print("=" * 65)
print(all_vols.describe().round(2).to_string())

print("\n" + "=" * 65)
print(" EFFICIENCY ANALYSIS ")
print("=" * 65)
print(estimators.efficiency_summary(21).round(3).to_string())

