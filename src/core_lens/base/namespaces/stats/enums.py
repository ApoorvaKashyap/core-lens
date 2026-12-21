"""Method enums and errors for the stats namespace."""

from __future__ import annotations

from enum import Enum


class CorrelateMethod(Enum):
    """Correlation methods.

    Attributes:
        PEARSON: Pearson correlation coefficient.
        SPEARMAN: Spearman rank correlation.
        KENDALL: Kendall Tau correlation.

    """

    PEARSON = "pearson"
    SPEARMAN = "spearman"
    KENDALL = "kendall"


class TestMethod(Enum):
    """Statistical hypothesis testing methods.

    Attributes:
        T_TEST: Student's t-test.
        MANN_WHITNEY: Mann-Whitney U test.
        WILCOXON: Wilcoxon signed-rank test.
        KS: Kolmogorov-Smirnov test.
        CHI_SQUARE: Chi-square test.
        KRUSKAL: Kruskal-Wallis H test; always used for more than two groups.

    """

    __test__ = False
    T_TEST = "t-test"
    MANN_WHITNEY = "mann-whitney"
    WILCOXON = "wilcoxon"
    KS = "ks"
    CHI_SQUARE = "chi-square"
    KRUSKAL = "kruskal"


class ChangeMethod(Enum):
    """Methods for calculating change over time.

    Attributes:
        ABSOLUTE: Absolute difference between the values in two single years (default).
        PERCENTAGE: Percentage change between the values in two single years.
        TREND: Linear trend over every year from ``from_period`` to ``to_period``.

    """

    ABSOLUTE = "absolute"
    PERCENTAGE = "percentage"
    TREND = "trend"


class AnomalyCrossMethod(Enum):
    """Methods for detecting cross-sectional anomalies.

    Attributes:
        ZSCORE: Z-score method.
        IQR: Interquartile range method.
        PERCENTILE: Percentile-based method.
        THRESHOLD: Fixed threshold method.

    """

    ZSCORE = "zscore"
    IQR = "iqr"
    PERCENTILE = "percentile"
    THRESHOLD = "threshold"


class AnomalyTsMethod(Enum):
    """Methods for detecting time-series anomalies.

    Attributes:
        STL: Seasonal-Trend decomposition using LOESS.
        CUSUM: Cumulative sum control chart.
        MAD: Median Absolute Deviation.

    """

    STL = "stl"
    CUSUM = "cusum"
    MAD = "mad"


class SimilarityMethod(Enum):
    """Methods for calculating similarity or distance.

    Attributes:
        EUCLIDEAN: Euclidean distance.
        COSINE: Cosine similarity.
        MAHALANOBIS: Mahalanobis distance.
        MANHATTAN: Manhattan distance.

    """

    EUCLIDEAN = "euclidean"
    COSINE = "cosine"
    MAHALANOBIS = "mahalanobis"
    MANHATTAN = "manhattan"


class CorrelationError(ValueError):
    """Raised when correlation cannot be computed (e.g. fewer than 2 columns)."""
