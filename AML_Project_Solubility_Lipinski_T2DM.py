# %% [markdown]
# # From molecule to prediction: solubility, Lipinski's rule and type 2 diabetes screening
#
# **Applied Machine Learning (Basic) - course project** | University of Bologna | Student Name and Matricola ID: *(Bita Rahmani 0001207312)*
#
# **The question.** Machine learning needs numbers; chemistry gives us molecules. Can we (A) predict how well a molecule dissolves in water, (B) predict from its structure whether it breaks Lipinski's rule of five, and (C) use these tools to triage a screening library for **type 2 diabetes (T2DM)** drug-discovery candidates, without fooling ourselves about how good the models really are?
#
# **How it is built.** The workflow, the vocabulary and the style follow the course notebooks (checklist-style EDA, `fit` on the training set only, one test harness for all algorithms, cross-validation, "what we see" / "summary: what we did - what's next"), applied to molecules: SMILES text -> RDKit descriptors and fingerprints -> scikit-learn.
#
# | Part | Question | Data | Result at a glance |
# |---|---|---|---|
# | **A** (sections 1-12) | Regression: logS of a molecule. Classification: poorly soluble or not | ESOL / Delaney, 1117 molecules, 198 usable descriptors | Tuned SVR, test **RMSE 0.70** (95 % CI 0.59-0.82), R² 0.91 on a random split; **0.61** (0.51-0.71) on a scaffold split. Reference points: the mean predictor 2.29, the classical 4-descriptor ESOL equation 1.20 |
# | **B** (13-16) | Does a molecule violate Lipinski's rule of five, from structure alone? | 30,000 random ZINC molecules; 1.6 % positives | Leakage demo (the four defining quantities give 1.000). Honest model: PR-AUC **0.47** (0.38-0.56) random split, **0.29** (0.20-0.38) scaffold split; chance 0.016 |
# | **C** (17-20) | Which library molecules are ADME-favourable *and* similar to approved T2DM drugs? | The 30,000 molecules and 21 approved antidiabetic drugs | 75.6 % ADME-favourable; 253 of them in the top 1 % of similarity to a drug (best 0.47). The similarity score recognises analogues of known drugs (leave-one-drug-out AUC 0.80) but not new chemotypes (leave-class-out 0.38) |
#
# **Checklist of the course and where to find it:** data first look and EDA (2-4), cleaning (3, 5), scaling with fit/transform (6), linear regression three ways (7), feature selection and PCA (8), resampling schemes (9), regression and classification metrics, two confusion matrices (10), comparison of algorithms on identical folds (11), grid vs. random search and the final model (12). **Beyond the course:** scaffold split, nested cross-validation, bootstrap confidence intervals, applicability domain, a deliberate leakage trap, PR-AUC for unbalanced classes, validation of a similarity score by leave-one-drug-out and leave-class-out.
#
# **How to run it.** `Run all` from top to bottom, about 10 minutes on two CPU cores (the slowest steps, the descriptors of the 30,000 library molecules, are cached in `cache/`). Everything is seeded (`SEED = 42`). The first cell installs RDKit if needed; the ESOL and ZINC250k tables are downloaded once into `data/` (the lecturer's `dataset-linear-regression.csv` is optional). Figures go to `figures/`, tables to `results/`.

# %% [markdown]
# ## 0. Setup
#
# One cell that installs what is missing, imports everything we need, fixes the random seed and creates the folders. Run it first.

# %%
import importlib.util, subprocess, sys, time, pickle, urllib.request, warnings
from pathlib import Path

if importlib.util.find_spec("rdkit") is None:          # Colab does not ship RDKit
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "rdkit"])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy
from scipy.stats import loguniform, uniform, randint, spearmanr, wilcoxon

import rdkit
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, Crippen, Lipinski, QED, rdMolDescriptors, rdFingerprintGenerator, Draw
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog("rdApp.*")

import sklearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, Binarizer
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold, ShuffleSplit, LeaveOneOut, GroupKFold,
                                     cross_val_score, cross_val_predict, cross_validate, GridSearchCV, RandomizedSearchCV)
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score, accuracy_score, log_loss, roc_auc_score,
                             average_precision_score, confusion_matrix, classification_report, roc_curve, precision_recall_curve)
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE, SelectFromModel
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.svm import SVR, SVC, LinearSVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyRegressor, DummyClassifier

print("python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__, "| scikit-learn", sklearn.__version__,
      "| scipy", scipy.__version__, "| rdkit", rdkit.__version__)

SEED = 42
np.random.seed(SEED)
DATA, FIG, RES, CACHE = (Path(p) for p in ("data", "figures", "results", "cache"))
for p in (DATA, FIG, RES, CACHE):
    p.mkdir(exist_ok=True)

BLUE, AQUA, ORANGE, RED, VIOLET, GREY = "#2a6fdb", "#1aa6a6", "#f08a24", "#d64045", "#7b4fc4", "#8a8f98"
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "axes.titlesize": 11, "axes.labelsize": 10, "legend.frameon": False})
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 50); pd.set_option("display.max_colwidth", 60)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

def save_fig(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.show()

def get_csv(filename, url):
    """use the local copy if present, otherwise download it (works the same on a laptop and on Colab)"""
    path = DATA / filename
    if not path.exists():
        print(f"downloading {filename} ...")
        urllib.request.urlretrieve(url, path)
    return path

def cached(name, fn):
    """tiny pickle cache for slow steps: delete the ./cache folder to recompute everything from scratch"""
    path = CACHE / f"{name}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    out = fn()
    pickle.dump(out, open(path, "wb"))
    return out

def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))

# %% [markdown]
# # PART A. Predicting aqueous solubility (regression)
#
# ## 1. Load the data
#
# The ESOL / Delaney data set: 1128 small molecules with **measured aqueous solubility** `logS` (log10 of mol/L). Each molecule is a SMILES string,
# i.e. text. The course question *"how do we go from the raw data to a number a model can use?"* is, here, the question *"how do we go from a
# molecule to a vector?"* - we will use RDKit descriptors.

# %%
ESOL_URL = "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/delaney-processed.csv"
raw = pd.read_csv(get_csv("delaney.csv", ESOL_URL))
df = pd.DataFrame({"name": raw["Compound ID"].astype(str).str.strip(),
                   "smiles": raw["smiles"].astype(str).str.strip(),
                   "logS": raw["measured log solubility in mols per litre"].astype(float)})
df.head(8)

# %% [markdown]
# ## 2. First look at the raw data
#
# Following the course checklist: dimensions, data types, missing entries, descriptive statistics.

# %%
print("shape:", df.shape)
print("\ndata types:\n", df.dtypes)
print("\nmissing entries per column:\n", df.isna().sum())
print("\ndescriptive statistics of the target:\n", df["logS"].describe().round(3))
df["smiles_len"] = df["smiles"].str.len()
print("\nSMILES string length: min %d, median %d, max %d" % (df.smiles_len.min(), df.smiles_len.median(), df.smiles_len.max()))

# %% [markdown]
# **What we see.**
#
# * 1128 rows and 3 columns (`name`, `smiles`, `logS`), no missing values: there is nothing to impute. `smiles` is text and cannot be given to a model as it is.
# * The target spans from -11.6 to +1.58 (about 13 orders of magnitude of solubility, which is why we work on the log scale). Mean -3.05, median -2.86, sd 2.10: a molecule of typical solubility dissolves at about 10^-3 mol/L, roughly 1 mM.
# * The 25 % quantile is further from the median than the 75 % quantile (-4.32 vs. -2.86 on one side, -1.60 on the other): the distribution has a longer tail towards the *poorly soluble* molecules (left-skewed).
# * SMILES strings are short (median 20 characters): these are small molecules.

# %% [markdown]
# ## 3. Cleaning at the molecule level and computing the descriptors
#
# *Data cleaning* for molecules is not "fill the missing values" but: (1) can every SMILES be parsed? (2) is the same molecule listed twice under
# different spellings? We convert each SMILES to a canonical form (one spelling per molecule) and drop duplicates.

# %%
def clean_molecules(frame):
    out, n_invalid = [], 0
    for i, r in frame.iterrows():
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            n_invalid += 1
            continue
        out.append({"name": r["name"], "smiles": Chem.MolToSmiles(m), "logS": r["logS"], "mol": m})
    clean = pd.DataFrame(out)
    n_dup = int(clean.duplicated("smiles").sum())
    return clean.drop_duplicates("smiles").reset_index(drop=True), n_invalid, n_dup

df, n_invalid, n_dup = clean_molecules(df)
cleaning_log = pd.DataFrame({"step": ["rows read", "SMILES that cannot be parsed", "duplicate molecules (same canonical SMILES)", "molecules kept"],
                             "count": [len(raw), n_invalid, n_dup, len(df)]}).set_index("step")
cleaning_log

# %%
# 217 RDKit descriptors + our own "aromatic proportion" (fraction of heavy atoms that are aromatic), the 4th term of the ESOL equation
ESOL4 = ["MolLogP", "MolWt", "NumRotatableBonds", "AromaticProportion"]

def featurize(mols):
    names = [n for n, _ in Descriptors.descList]
    rows = []
    for m in mols:
        r = []
        for _, f in Descriptors.descList:
            try:
                r.append(float(f(m)))
            except Exception:
                r.append(np.nan)
        rows.append(r)
    X = pd.DataFrame(rows, columns=names)
    X["AromaticProportion"] = [sum(a.GetIsAromatic() for a in m.GetAtoms()) / max(m.GetNumHeavyAtoms(), 1) for m in mols]
    return X

t0 = time.time()
X_all = cached("esol_descriptors", lambda: featurize(list(df["mol"])))
y = df["logS"].values
print(f"descriptor matrix: {X_all.shape[0]} molecules x {X_all.shape[1]} descriptors  ({time.time() - t0:.1f}s)")
X_all.iloc[:5, :8]

# %% [markdown]
# **What we see.** All 1128 SMILES can be parsed. 11 molecules are listed twice under different spellings (same canonical SMILES) and are removed, leaving 1117. Removing duplicates is not cosmetic: an identical molecule in the training *and* in the test set would be "predicted" by memory and make the test score optimistic.
#
# RDKit turns each molecule into 218 numbers (its 217 built-in 2D descriptors plus the *aromatic proportion* of the ESOL equation): every molecule is now a row of a numerical table, the starting point of all the course notebooks. These descriptors are computed from the structure alone, never from the measured logS, so computing them for all molecules before splitting does not leak information about the target.

# %% [markdown]
# ## 4. Exploratory data analysis (EDA)
#
# The checklist from the course: dimensions, types, descriptive statistics, class distribution, correlations, skews - and then plots.
# We study first the four classic ESOL descriptors (they have a chemical meaning), then the whole descriptor table.

# %%
eda = X_all[ESOL4].copy()
eda["logS"] = y
print("descriptive statistics:")
display(eda.describe().round(3))
print("skew of the target and ESOL descriptors:\n", eda.skew().round(2))

# %%
# the whole descriptor table: what kind of columns are they?
A = X_all.values.astype(float)
print("all %d descriptors:" % A.shape[1])
print("  descriptors with missing/inf entries :", int((~np.isfinite(A)).any(axis=0).sum()))
print("  constant descriptors (1 unique value) :", int((X_all.nunique() <= 1).sum()))
print("  descriptors with |skew| > 2            :", int((X_all.skew().abs() > 2).sum()))
big = X_all.abs().max().idxmax()
print("  largest absolute value in the table    : %.3g ( %s )" % (X_all.abs().max().max(), big))
sd = X_all.std()
print("  range of column standard deviations    : %.3g  ..  %.3g" % (sd.min(), sd.max()))

# %%
# class distribution: logS is a regression target, but "is it soluble?" is a natural classification question (threshold -4: logS >= -4 means >= 0.1 mM)
THRESHOLD = -4.0
y_cls = (y >= THRESHOLD).astype(int)
print("soluble (logS >= %.0f)  %d\npoorly soluble          %d\nshare of soluble: %.1f%%" %
      (THRESHOLD, y_cls.sum(), len(y_cls) - y_cls.sum(), 100 * y_cls.mean()))
pearson = eda.corr(method="pearson")
pearson.round(2)

# %%
# plots 1: univariate (histogram, boxplot) and each variable against the target
fig, axes = plt.subplots(3, 5, figsize=(16, 8.5))
for j, c in enumerate(eda.columns):
    axes[0, j].hist(eda[c], bins=30, color=BLUE, edgecolor="white"); axes[0, j].set_title(c)
    axes[1, j].boxplot(eda[c], orientation="horizontal", patch_artist=True, boxprops=dict(facecolor=AQUA, alpha=0.5), medianprops=dict(color="black"))
    axes[1, j].set_yticks([])
    if c != "logS":
        axes[2, j].scatter(eda[c], eda["logS"], s=6, alpha=0.4, color=ORANGE); axes[2, j].set_xlabel(c); axes[2, j].set_ylabel("logS" if j == 0 else "")
    else:
        s = np.sort(eda[c]); axes[2, j].plot(s, np.arange(1, len(s) + 1) / len(s), color=VIOLET); axes[2, j].set_xlabel("logS"); axes[2, j].set_title("empirical CDF")
axes[0, 0].set_ylabel("histogram"); axes[1, 0].set_ylabel("boxplot")
fig.tight_layout(); save_fig(fig, "01_univariate_plots.png")

# %%
# plots 2: correlations - between the four descriptors and the target, and the 15 descriptors most correlated with logS (out of 218)
with np.errstate(invalid="ignore", divide="ignore"):          # constant descriptors have no correlation: 0/0 gives NaN, which we drop
    corr_all = X_all.corrwith(pd.Series(y)).dropna()
top15 = corr_all.reindex(corr_all.abs().sort_values(ascending=False).index)[:15][::-1]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
sns.heatmap(pearson, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[0], cbar=False, square=True)
axes[0].set_title("Pearson correlation: ESOL descriptors and logS")
axes[1].barh(top15.index, top15.values, color=[BLUE if v > 0 else RED for v in top15.values])
axes[1].set_xlabel("Pearson r with logS"); axes[1].set_title("Top 15 of 218 descriptors by |r| with logS")
fig.tight_layout(); save_fig(fig, "02_correlations.png")

# %%
# plots 3: scatter matrix
pd.plotting.scatter_matrix(eda, figsize=(11, 11), diagonal="hist", alpha=0.4, s=8, color=BLUE, hist_kwds=dict(bins=30, color=AQUA))
plt.suptitle("Scatter matrix of the ESOL descriptors and logS", y=0.92)
plt.savefig(FIG / "03_scatter_matrix.png", bbox_inches="tight"); plt.show()

# redundancy among all descriptors: pairs with |r| > 0.95
C = X_all.loc[:, X_all.nunique() > 1].corr().abs().values   # constant columns left out
n_pairs = int((np.triu(C, 1) > 0.95).sum())
print("descriptor pairs with |r| > 0.95: %d of %d pairs" % (n_pairs, C.shape[0] * (C.shape[0] - 1) // 2))

# %% [markdown]
# **What we see** (figures 01-04).
#
# * **Target.** 780 molecules are soluble (logS >= -4) and 337 poorly soluble: 69.8 % / 30.2 %. A classifier that always answers *soluble* would be right about 70 % of the time: this is the baseline for the classification questions below.
# * **The four ESOL descriptors.** MolLogP is roughly symmetric (skew 0.06, mean 2.45); molecular weight is right-skewed (0.91; median 182, maximum 781); the number of rotatable bonds is strongly right-skewed (2.16; median 1, maximum 23); the aromatic proportion has a large spike at 0 (the non-aromatic molecules; the 25 % quantile is 0). The units and ranges are completely different (MolWt 16-781, AromaticProportion 0-1): this is why scaling comes next.
# * **Relation with logS.** logP has the strongest correlation (r = -0.83), then molecular weight (-0.64); rotatable bonds (-0.25) and aromatic proportion (-0.26) are weak. The scatter plots show why: logS falls almost linearly with logP, while against the rotatable-bond count and the aromatic proportion there is only a diffuse cloud.
# * **Correlation among the predictors** is moderate (logP-MW 0.48, MW-RotB 0.40, RotB-AP -0.30): nothing like the redundancy of the full table.
# * **The full table.** 18 of the 218 descriptors are constant, 126 have |skew| > 2, the largest value is 1.46e12 (`Ipc`) and 71 of the 19,900 descriptor pairs have |r| > 0.95. The strongest correlations with logS are again lipophilicity and *size* (MolMR, LabuteASA, Chi0v, heavy-atom weight: all negative, bigger molecules are less soluble). The only positive entry, `FpDensityMorgan1` (+0.60), is a density per heavy atom that is higher for small molecules (r = -0.35 with the heavy-atom count).
# * **Consequences for the pipeline:** drop constant columns, tame the extreme values, put the features on comparable scales, and expect collinearity (a plain least-squares fit on all 198 descriptors will be unstable, see section 11).
#
# **Questions.** (1) logP and MW are correlated at 0.48: what do you expect for their individual coefficients when both are in a linear model? (2) Change `THRESHOLD` to -3 and re-run from here: how do the class balance and the "always soluble" baseline change?

# %% [markdown]
# ## 5. Descriptor-level cleaning and the train/test splits
#
# What the exploration told us about the numerical table (see the numbers above):
# constant columns carry no information, some descriptors have astronomically large values (`Ipc`) and are extremely skewed, and the
# columns live on completely different scales. These steps **learn statistics from data** (medians, clip limits), so we wrap them in a
# scikit-learn transformer that is `fit` on the training data only and then reused for the test data.

# %%
class DescriptorCleaner(BaseEstimator, TransformerMixin):
    """inf -> NaN -> median imputation, drop constant columns, clip outliers to the [q, 1-q] quantiles.
    Everything is learned in fit() from the TRAINING data only."""
    def __init__(self, clip_q=0.001):
        self.clip_q = clip_q

    def fit(self, X, y=None):
        self.columns_ = list(X.columns) if hasattr(X, "columns") else None
        A = np.asarray(X, dtype=float)
        A = np.where(np.isfinite(A), A, np.nan)
        med = np.nanmedian(A, axis=0)
        self.median_ = np.where(np.isfinite(med), med, 0.0)
        A = np.where(np.isnan(A), self.median_, A)
        self.keep_ = A.std(axis=0) > 0
        A = A[:, self.keep_]
        self.lo_, self.hi_ = np.quantile(A, [self.clip_q, 1 - self.clip_q], axis=0)
        return self

    def transform(self, X):
        A = np.asarray(X, dtype=float)
        A = np.where(np.isfinite(A), A, np.nan)
        A = np.where(np.isnan(A), self.median_, A)
        return np.clip(A[:, self.keep_], self.lo_, self.hi_)

    @property
    def kept_columns_(self):
        return [c for c, k in zip(self.columns_, self.keep_) if k]

# %%
# splits: (1) a classical stratified random split, (2) a scaffold split: whole families of molecules (Bemis-Murcko
# scaffolds = ring systems) go either to train or to test, so test molecules are structurally new. Harder, and more realistic
# for drug discovery, where we always want to predict for NEW chemistry.
def scaffold_split(mols, test_frac=0.2):
    scaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) or f"acyclic_{i}" for i, m in enumerate(mols)]   # molecules without rings: each is its own group
    groups = pd.Series(range(len(mols))).groupby(pd.Series(scaf)).apply(list)
    groups = sorted(groups, key=len, reverse=True)           # biggest families first -> go to train
    n_test, tr, te = int(test_frac * len(mols)), [], []
    for g in groups:
        (tr if len(tr) + len(g) <= len(mols) - n_test else te).extend(g)
    return np.array(tr), np.array(te), np.array(scaf)

mols = list(df["mol"])
idx = np.arange(len(df))
tr_r, te_r = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y_cls)
tr_s, te_s, scaffolds = scaffold_split(mols)

split_table = pd.DataFrame({
    "split": ["random", "scaffold"],
    "n_train": [len(tr_r), len(tr_s)], "n_test": [len(te_r), len(te_s)],
    "mean logS train": [y[tr_r].mean(), y[tr_s].mean()], "mean logS test": [y[te_r].mean(), y[te_s].mean()],
    "% soluble train": [100 * y_cls[tr_r].mean(), 100 * y_cls[tr_s].mean()],
    "% soluble test": [100 * y_cls[te_r].mean(), 100 * y_cls[te_s].mean()],
    "test scaffolds seen in train": [len(set(scaffolds[te_r]) & set(scaffolds[tr_r])), len(set(scaffolds[te_s]) & set(scaffolds[tr_s]))],
}).round(2)
split_table

# %%
# what the cleaner does when fitted on the random-split training set
cl = DescriptorCleaner().fit(X_all.iloc[tr_r])
Xtr_clean = cl.transform(X_all.iloc[tr_r])
print("columns before / after cleaning:", X_all.shape[1], "/", Xtr_clean.shape[1])
print("largest absolute value before / after: %.3g / %.3g" % (np.abs(X_all.iloc[tr_r].values).max(), np.abs(Xtr_clean).max()))
print("dropped (constant) descriptors:", sorted(set(X_all.columns) - set(cl.kept_columns_))[:8], "...")

# %% [markdown]
# **What we see.**
#
# * *Cleaner.* Fitted on the training molecules, it removes 20 constant columns (218 -> 198), replaces non-finite entries by the median and clips each column to its 0.1 %-99.9 % quantile range. Clipping helps but does not solve everything: the largest absolute value only falls from 5.3e9 to 2.4e9 (the `Ipc` descriptor grows exponentially with molecule size), one more reason for the scaler that follows.
# * *Random split* (stratified by solubility class): 893 training / 224 test molecules with practically the same mean logS (-3.04 vs. -3.11) and class balance (69.9 % vs. 69.6 % soluble). 37 distinct test scaffolds also occur in the training set.
# * *Scaffold split* (whole Bemis-Murcko scaffold families go either to train or to test): 894 / 223 molecules and **no scaffold in common**. The test set is not only "new molecules", it is also *shifted*: mean logS -2.57 against -3.17 in training, 76.7 % soluble against 68.1 %. This shift is a property of the split, not of the model, and we keep it in mind when we compare the two test scores in section 12.
#
# **Why two splits?** The random split answers *"how well do we predict molecules like the ones we have seen?"*; the scaffold split answers *"how well do we predict molecules built on ring systems we have never seen?"*, which is the situation of a drug-discovery project. A model that is good only on the first is much less useful.

# %% [markdown]
# ## 6. Feature scaling
#
# The four recipes from the course (rescale, standardize, normalize, binarize), applied with the *fit first, transform later* idiom:
# the scaler learns its parameters from the **training** set and the test set is only transformed.

# %%
Xtr4, Xte4 = X_all.loc[tr_r, ESOL4].values, X_all.loc[te_r, ESOL4].values
ytr, yte = y[tr_r], y[te_r]

scalers = {
    "original": None,
    "MinMaxScaler (0-1)": MinMaxScaler().fit(Xtr4),
    "StandardScaler (mean 0, sd 1)": StandardScaler().fit(Xtr4),
    "Normalizer (row length 1)": Normalizer().fit(Xtr4),
    "Binarizer (threshold 0)": Binarizer(threshold=0.0).fit(Xtr4),
}
rows = []
for name, sc in scalers.items():
    Z = Xtr4 if sc is None else sc.transform(Xtr4)
    rows.append({"transform": name, "feature means": np.round(Z.mean(0), 2).tolist(), "feature sds": np.round(Z.std(0), 2).tolist(),
                 "min": round(float(Z.min()), 2), "max": round(float(Z.max()), 2)})
pd.DataFrame(rows).set_index("transform")

# %%
# the scaler was fitted on TRAIN only, so the TEST set does not come out exactly mean 0 / sd 1 (and that is correct)
ss = scalers["StandardScaler (mean 0, sd 1)"]
print("train means:", ss.transform(Xtr4).mean(0).round(3), "| test means:", ss.transform(Xte4).mean(0).round(3))

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].boxplot(Xtr4, tick_labels=ESOL4, patch_artist=True, boxprops=dict(facecolor=BLUE, alpha=0.5), medianprops=dict(color="black"))
axes[0].set_yscale("symlog"); axes[0].set_title("Original features (log-like axis!)")
axes[1].boxplot(ss.transform(Xtr4), tick_labels=ESOL4, patch_artist=True, boxprops=dict(facecolor=AQUA, alpha=0.5), medianprops=dict(color="black"))
axes[1].set_title("After standardization")
for ax in axes: ax.tick_params(axis="x", rotation=15)
fig.tight_layout(); save_fig(fig, "04_scaling_effect.png")

# %%
# Does scaling matter? Same four features, same split, different scaling, three different models (test RMSE, logS units).
models_for_scaling = {"LinearRegression": LinearRegression(), "Ridge (alpha=10)": Ridge(alpha=10), "KNN (k=5)": KNeighborsRegressor(5)}
scale_options = {"no scaling": None, "MinMax": MinMaxScaler(), "Standard": StandardScaler(), "Normalizer (rows)": Normalizer()}
res = {}
for mname, model in models_for_scaling.items():
    res[mname] = {}
    for sname, sc in scale_options.items():
        pipe = Pipeline([("scale", clone(sc) if sc is not None else "passthrough"), ("model", clone(model))])
        res[mname][sname] = rmse(yte, pipe.fit(Xtr4, ytr).predict(Xte4))
scaling_table = pd.DataFrame(res).T.round(3)
scaling_table

# %% [markdown]
# **What we see.**
#
# * *Fit first, transform later.* After `fit` on the training set the training means are 0 and the standard deviations 1, but the **test** means are not exactly 0 (0.051, -0.033, -0.025, 0.044). This is what a leak-free scaler looks like: scaling the test set with its own statistics would give exactly 0, and would be a leak.
# * **Linear regression does not care** about the scale of its inputs: RMSE 1.156 for none / MinMax / standard scaling (the fitted function is the same, only the units of the coefficients change).
# * **Ridge does care**, because it penalises the *size* of the coefficients: after MinMax scaling a feature such as MolWt (a range of several hundred daltons squeezed into 0-1) needs a coefficient several hundred times larger, so the same alpha = 10 penalises it much harder and the test RMSE worsens from 1.158 to 1.396.
# * **KNN lives on distances**, so it benefits most: from 1.303 on the raw data (where MolWt dominates every distance) to 0.864 with MinMax and 0.859 with standardisation.
# * **Normalizer is the wrong tool here.** It rescales each *row* to unit length; in a row where MolWt is in the hundreds, the other three descriptors become about 0.01 (the mean of the MolWt column is 1.00 afterwards). We destroyed the information: RMSE 2.09 for linear regression, almost the 2.29 of the mean baseline. It is meant for objects whose components are comparable (spectra, word counts), not for descriptors with different units. The Binarizer (threshold 0) is equally meaningless here: 94 % of the molecules have logP > 0.
#
# **Rule of thumb for this course:** standardise the features for anything that uses distances or penalties (KNN, SVM, Ridge/Lasso, PCA, gradient descent); trees do not need it.

# %% [markdown]
# ## 7. Linear regression, three ways
#
# We use the four classic ESOL descriptors, so that every coefficient has a chemical meaning:
# $\widehat{\log S} = \theta_0 + \theta_1\,\text{logP} + \theta_2\,\text{MW} + \theta_3\,\text{RotB} + \theta_4\,\text{AromProp}$.
#
# 1. **from scratch** with NumPy, via the normal equation $\theta = (X^TX)^{-1}X^Ty$
# 2. **scikit-learn** `LinearRegression` (also an analytical solution)
# 3. **our own gradient descent**, minimising $J(\theta) = \frac{1}{2m}\lVert X\theta - y\rVert^2$ with updates $\theta \leftarrow \theta - \alpha\,\frac{1}{m}X^T(X\theta - y)$
#
# If everything is right, all three must give the same parameters.

# %%
def add_bias(X):
    return np.c_[np.ones(len(X)), X]

# (1) from scratch: normal equation (np.linalg.solve is numerically safer than forming the inverse)
def fit_normal_equation(X, y):
    Xb = add_bias(X)
    return np.linalg.solve(Xb.T @ Xb, Xb.T @ y)

def predict_linear(theta, X):
    return add_bias(X) @ theta

# (3) gradient descent (batch)
def gradient_descent(X, y, alpha, n_iter, theta0=None):
    Xb = add_bias(X)
    m = len(y)
    theta = np.zeros(Xb.shape[1]) if theta0 is None else theta0.copy()
    losses = []
    for _ in range(n_iter):
        resid = Xb @ theta - y
        loss = (resid @ resid) / (2 * m)
        losses.append(loss)
        if not np.isfinite(loss) or loss > 1e12:          # diverged: stop
            break
        theta = theta - alpha * (Xb.T @ resid) / m
    return theta, np.array(losses)

theta_ne = fit_normal_equation(Xtr4, ytr)                                  # (1)
lin = LinearRegression().fit(Xtr4, ytr)                                    # (2)
theta_sk = np.r_[lin.intercept_, lin.coef_]

mu, sd = Xtr4.mean(0), Xtr4.std(0)                                         # (3) GD works on standardized features ...
theta_std, loss_std = gradient_descent((Xtr4 - mu) / sd, ytr, alpha=0.1, n_iter=2000)
coef_raw = theta_std[1:] / sd                                              # ... and we convert back to original units
theta_gd = np.r_[theta_std[0] - np.sum(coef_raw * mu), coef_raw]

delaney = np.array([0.16, -0.63, -0.0062, 0.066, -0.74])                   # published ESOL equation (Delaney 2004)
coef_table = pd.DataFrame({"normal equation (from scratch)": theta_ne, "scikit-learn": theta_sk,
                           "gradient descent (ours)": theta_gd, "Delaney 2004 (published)": delaney},
                          index=["intercept"] + ESOL4)
print("max |difference| normal equation vs scikit-learn : %.2e" % np.abs(theta_ne - theta_sk).max())
print("max |difference| normal equation vs gradient desc.: %.2e" % np.abs(theta_ne - theta_gd).max())
coef_table.round(4)

# %%
# the three solutions predict the same test values
pred = {"normal equation": predict_linear(theta_ne, Xte4), "scikit-learn": lin.predict(Xte4), "gradient descent": predict_linear(theta_gd, Xte4)}
perf = pd.DataFrame({k: {"test RMSE": rmse(yte, p), "test MAE": mean_absolute_error(yte, p), "test R2": r2_score(yte, p)} for k, p in pred.items()})
perf["mean baseline"] = [rmse(yte, np.full(len(yte), ytr.mean())), mean_absolute_error(yte, np.full(len(yte), ytr.mean())), 0.0]
perf.round(4)

# %%
# gradient descent in detail: (a) the learning rate alpha, (b) why scaling matters
Ztr = (Xtr4 - mu) / sd
J_opt = float(np.mean((add_bias(Ztr) @ theta_std - ytr) ** 2) / 2)          # loss at the analytical optimum
alphas = [0.003, 0.01, 0.1, 0.5, 1.0, 1.2, 2.5]
lr_rows, curves = [], {}
for a in alphas:
    th, L = gradient_descent(Ztr, ytr, alpha=a, n_iter=300)
    curves[a] = L
    lr_rows.append({"alpha": a, "iterations run": len(L), "final loss": L[-1] if len(L) == 300 else np.inf,
                    "excess over optimum": L[-1] - J_opt if len(L) == 300 else np.inf,
                    "outcome": "converged" if (len(L) == 300 and L[-1] - J_opt < 1e-6) else ("diverged" if len(L) < 300 else "too slow")})
lr_table = pd.DataFrame(lr_rows).set_index("alpha")

# unscaled features: huge feature (MolWt ~ 300) forces a tiny alpha, then the small features barely move
th_u, L_u = gradient_descent(Xtr4, ytr, alpha=1e-5, n_iter=100_000)
th_u_big, L_u_big = gradient_descent(Xtr4, ytr, alpha=1e-4, n_iter=100_000)
J_opt_raw = float(np.mean((add_bias(Xtr4) @ theta_ne - ytr) ** 2) / 2)

print("loss at the analytical optimum: %.4f" % J_opt)
print("UNSCALED features, alpha=1e-5, 100,000 iterations: loss %.4f (excess %.4f), max |param error| vs normal equation %.3f" %
      (L_u[-1], L_u[-1] - J_opt_raw, np.abs(th_u - theta_ne).max()))
print("UNSCALED features, alpha=1e-4: stopped after %d iterations (diverged)" % len(L_u_big))
print("condition number of X^T X, raw features: %.3g | standardized features: %.3g" %
      (np.linalg.cond(add_bias(Xtr4).T @ add_bias(Xtr4)), np.linalg.cond(add_bias(Ztr).T @ add_bias(Ztr))))
lr_table.round(6)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for a, c in zip([0.003, 0.01, 0.1, 0.5, 1.0], [GREY, VIOLET, BLUE, AQUA, ORANGE]):
    axes[0].plot(np.arange(1, len(curves[a]) + 1), curves[a] - J_opt + 1e-12, color=c, label=f"alpha = {a}")
axes[0].set_yscale("log"); axes[0].set_xlabel("iteration"); axes[0].set_ylabel("loss  J(theta) - J(optimum)")
axes[0].set_title("Standardized features: convergence vs learning rate"); axes[0].legend()
axes[1].plot(np.arange(1, 301), curves[0.1] - J_opt + 1e-12, color=BLUE, label="standardized, alpha = 0.1 (300 iterations)")
axes[1].plot(np.arange(1, len(L_u) + 1), L_u - J_opt_raw + 1e-12, color=RED, label="raw features, alpha = 1e-5 (100,000 iterations)")
axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("iteration"); axes[1].set_title("Why scaling matters for gradient descent")
axes[1].legend()
fig.tight_layout(); save_fig(fig, "05_gradient_descent.png")

# %%
# measured vs predicted for the linear model (test set) and its residuals
p = pred["normal equation"]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].scatter(yte, p, s=14, alpha=0.7, color=BLUE, edgecolor="white", linewidth=0.5)
lim = [min(yte.min(), p.min()) - 0.5, max(yte.max(), p.max()) + 0.5]
axes[0].plot(lim, lim, "--", color=GREY); axes[0].set(xlim=lim, ylim=lim, xlabel="measured logS", ylabel="predicted logS",
            title=f"4-descriptor linear model, test set (RMSE {rmse(yte, p):.2f}, R² {r2_score(yte, p):.2f})")
axes[1].hist(yte - p, bins=25, color=AQUA, edgecolor="white"); axes[1].axvline(0, color="black", lw=0.8)
axes[1].set(xlabel="residual (measured - predicted)", ylabel="molecules", title="Residuals")
fig.tight_layout(); save_fig(fig, "06_linear_model_fit.png")

# %%
# sanity check of our from-scratch code on the lecturer's practice data set (flower height from sepal size and species)
f = DATA / "dataset-linear-regression.csv"
if f.exists():
    flowers = pd.read_csv(f)
    Xf = np.c_[flowers[["sepal_length", "sepal_width"]].values, (flowers["flower_species"] == "Tulip").astype(float)]
    yf = flowers["flower_height"].values
    th_a = fit_normal_equation(Xf, yf)
    lin_f = LinearRegression().fit(Xf, yf)
    muf, sdf = Xf.mean(0), Xf.std(0)
    th_s, _ = gradient_descent((Xf - muf) / sdf, yf, alpha=0.1, n_iter=5000)
    cf = th_s[1:] / sdf
    th_g = np.r_[th_s[0] - np.sum(cf * muf), cf]
    print("lecturer's data (%d rows): max |normal eq - sklearn| = %.1e, max |normal eq - gradient descent| = %.1e" %
          (len(flowers), np.abs(th_a - np.r_[lin_f.intercept_, lin_f.coef_]).max(), np.abs(th_a - th_g).max()))
    print("R2 of the linear model on his data: %.3f" % r2_score(yf, predict_linear(th_a, Xf)))
else:
    print("(the lecturer's file dataset-linear-regression.csv is not in the data folder: this optional check is skipped)")

# %% [markdown]
# **What we see.**
#
# * *The three implementations agree.* The largest difference between the coefficients of the normal equation and those of scikit-learn / our gradient descent is 7e-15 / 5e-15, i.e. floating-point noise: our from-scratch code is correct.
# * *Reading the coefficients* (the other three held fixed). One more logP unit lowers logS by 0.74, the molecule becomes about 5.4 times (10^0.7351) less soluble; 100 Da more molecular weight lowers logS by 0.65 (a factor 4.5). Both agree with Delaney's published equation (-0.63 per logP unit, -0.0062 per Da). The aromatic-proportion coefficient has the same sign but half the size (-0.38 against -0.74). The rotatable-bond coefficient is tiny and has the *opposite* sign (-0.013 against +0.066): rotatable bonds correlate with molecular weight (r = 0.40), so their coefficient is poorly determined when MW is in the model. We have not tested whether it differs from zero (see the exercise).
# * *Performance on the test set.* RMSE 1.156, MAE 0.884, R² 0.744, against RMSE 2.288 and R² 0 for always predicting the training mean. The model explains about three quarters of the variance, but a typical error is still about one logS unit, a factor of ten in solubility.
# * *Gradient descent needs a good learning rate **and** scaled features.* On standardised features alpha = 0.1 reaches the analytical optimum in about 250 iterations, alpha = 0.5 and 1.0 in about 50; alpha = 0.003 and 0.01 are still far away after 300 iterations; alpha = 1.2 and 2.5 diverge (the loss becomes infinite). On the raw features the condition number of XᵀX is 6.1e5 (3.7 after standardisation): alpha 1e-4 already diverges after 11 iterations, and even 100,000 iterations with alpha = 1e-5 leave the loss 0.011 above the optimum with a parameter up to 0.31 off. The normal equation needs none of this, but inverting XᵀX is the numerically delicate step when features are collinear.
# * *The lecturer's own flower data* (200 rows, `dataset-linear-regression.csv`): our three implementations agree to 2e-13 and the linear model has R² 0.813: the same code is right on a second data set.
#
# **Exercise.** Draw 1000 bootstrap samples of the training set, refit the normal equation each time and look at the 95 % interval of every coefficient. Which coefficients are clearly different from zero? Is the sign of `NumRotatableBonds` stable?

# %% [markdown]
# ## 8. Feature selection
#
# We have 198 usable descriptors for 893 training molecules. Which of them actually help? Following the course we try four tools, all
# fitted on the **training set only** (selecting features on the full data set would leak information about the test molecules):
#
# 1. **univariate** statistics: `SelectKBest` with the F-test (linear relation with the target) and with mutual information
# 2. **recursive feature elimination** (`RFE`): fit a model, drop the weakest features, repeat
# 3. **model importance**: `ExtraTreesRegressor.feature_importances_`
# 4. **PCA**: not a selection, a *projection* onto uncorrelated directions

# %%
cl = DescriptorCleaner().fit(X_all.iloc[tr_r])
feat_names = np.array(cl.kept_columns_)
Xtr_c, Xte_c = cl.transform(X_all.iloc[tr_r]), cl.transform(X_all.iloc[te_r])
sc_c = StandardScaler().fit(Xtr_c)
Ztr_c, Zte_c = sc_c.transform(Xtr_c), sc_c.transform(Xte_c)
K = 10

f_scores, _ = f_regression(Ztr_c, ytr)
mi_scores = mutual_info_regression(Ztr_c, ytr, random_state=SEED)
rfe = RFE(Ridge(alpha=10), n_features_to_select=K, step=5).fit(Ztr_c, ytr)
et = ExtraTreesRegressor(n_estimators=300, random_state=SEED, n_jobs=2).fit(Ztr_c, ytr)

selected = {
    "F-test": feat_names[np.argsort(f_scores)[::-1][:K]],
    "mutual information": feat_names[np.argsort(mi_scores)[::-1][:K]],
    "RFE (Ridge)": feat_names[rfe.support_],
    "ExtraTrees importance": feat_names[np.argsort(et.feature_importances_)[::-1][:K]],
}
top_table = pd.DataFrame({k: list(v) for k, v in selected.items()}, index=range(1, K + 1))
top_table.index.name = "rank"
top_table

# %%
# which features are chosen by several methods?
votes = pd.Series([f for v in selected.values() for f in v]).value_counts()
print("features chosen by 3 or 4 of the 4 methods:\n", votes[votes >= 3].to_string())
print("\nESOL's four descriptors and the number of methods that choose them:")
print({f: int(votes.get(f, 0)) for f in ESOL4})

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
o = np.argsort(f_scores)[::-1][:15][::-1]
axes[0].barh(feat_names[o], f_scores[o], color=BLUE); axes[0].set_xlabel("F statistic"); axes[0].set_title("Univariate F-test: top 15")
o = np.argsort(et.feature_importances_)[::-1][:15][::-1]
axes[1].barh(feat_names[o], et.feature_importances_[o], color=AQUA); axes[1].set_xlabel("importance"); axes[1].set_title("ExtraTrees importance: top 15")
fig.tight_layout(); save_fig(fig, "07_feature_selection.png")

# %%
# the right question: does the selection help prediction?  Selection is part of the model, so we put it INSIDE the pipeline and
# cross-validate on the training set (10-fold). Ridge(alpha=10) is used as a stable learner on the standardized descriptors.
cv10 = KFold(n_splits=10, shuffle=True, random_state=SEED)
ks = [1, 2, 3, 4, 5, 8, 10, 15, 20, 30, 50, 75, 100, 150, len(feat_names)]
curve = []
with warnings.catch_warnings():                       # near-constant columns give a harmless 0/0 inside the F-test of some folds
    warnings.simplefilter("ignore", RuntimeWarning)
    for k in ks:
        pipe = Pipeline([("sel", SelectKBest(f_regression, k=k)), ("ridge", Ridge(alpha=10))])
        s = -cross_val_score(pipe, Ztr_c, ytr, cv=cv10, scoring="neg_root_mean_squared_error")
        curve.append((k, s.mean(), s.std()))
curve = pd.DataFrame(curve, columns=["k", "cv_rmse", "cv_sd"]).set_index("k")
k_sel = int(curve.cv_rmse[curve.index < len(feat_names)].idxmin())        # best k when a real selection is made

fig, ax = plt.subplots(figsize=(7.5, 4))
ax.errorbar(curve.index, curve.cv_rmse, yerr=curve.cv_sd, marker="o", color=BLUE, capsize=3)
ax.set_xscale("log"); ax.set_xlabel("number of selected descriptors k (log scale)"); ax.set_ylabel("10-fold CV RMSE of logS")
ax.set_title("Feature selection inside the CV loop: error vs k")
ax.axvline(k_sel, ls="--", color=GREY); ax.text(k_sel * 0.95, curve.cv_rmse.max() * 0.97, f"best k with selection = {k_sel}", color=GREY, ha="right")
fig.tight_layout(); save_fig(fig, "08_selection_curve.png")
curve.round(3).T

# %%
# test-set comparison of the feature sets (each set is fixed beforehand; nothing is tuned on the test set)
def test_rmse_for(cols, alpha=10):
    ix = [list(feat_names).index(c) for c in cols]
    m = Ridge(alpha=alpha).fit(Ztr_c[:, ix], ytr)
    return rmse(yte, m.predict(Zte_c[:, ix]))

fs_rows = [{"feature set": "ESOL 4 descriptors", "n features": 4, "test RMSE": test_rmse_for(ESOL4)}]
for name, cols in selected.items():
    fs_rows.append({"feature set": f"top 10 by {name}", "n features": K, "test RMSE": test_rmse_for(cols)})
fs_rows.append({"feature set": f"F-test top {k_sel} (best CV k below 'all')", "n features": k_sel,
                "test RMSE": test_rmse_for(feat_names[np.argsort(f_scores)[::-1][:k_sel]])})
fs_rows.append({"feature set": "all cleaned descriptors", "n features": len(feat_names), "test RMSE": test_rmse_for(feat_names)})
fs_table = pd.DataFrame(fs_rows).set_index("feature set").round(3)
fs_table

# %%
# PCA: project the standardized descriptors on uncorrelated directions ordered by variance
pca = PCA().fit(Ztr_c)
cum = np.cumsum(pca.explained_variance_ratio_)
n90, n95, n99 = [int(np.searchsorted(cum, t) + 1) for t in (0.90, 0.95, 0.99)]
print(f"components for 90% / 95% / 99% of the variance: {n90} / {n95} / {n99}   (out of {Ztr_c.shape[1]} standardized descriptors)")
print("first 5 components explain", (100 * pca.explained_variance_ratio_[:5]).round(1), "% of the variance")
load = pd.Series(pca.components_[0], index=feat_names).sort_values(key=np.abs, ascending=False)
print("largest loadings on PC1:", {k: round(float(v), 2) for k, v in load.head(5).items()})

pcr = []
for n in [2, 5, 10, 20, 40, 80]:
    p_ = PCA(n_components=n).fit(Ztr_c)
    m = LinearRegression().fit(p_.transform(Ztr_c), ytr)
    pcr.append((n, rmse(yte, m.predict(p_.transform(Zte_c)))))
pcr = pd.DataFrame(pcr, columns=["n components", "test RMSE (linear regression on PCs)"]).set_index("n components").round(3)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(np.arange(1, 61), cum[:60], marker=".", color=BLUE); axes[0].axhline(0.95, ls="--", color=GREY)
axes[0].set(xlabel="number of principal components", ylabel="cumulative explained variance", title="PCA scree (first 60 components)")
sc_ = axes[1].scatter(Ztr_c @ pca.components_[0], Ztr_c @ pca.components_[1], c=ytr, cmap="viridis", s=10)
axes[1].set(xlabel="PC1", ylabel="PC2", title="First two components, coloured by logS"); fig.colorbar(sc_, ax=axes[1], label="logS")
fig.tight_layout(); save_fig(fig, "09_pca.png")
pcr

# %% [markdown]
# **What we see.**
#
# * *Who is chosen.* `MolLogP` is selected by all four methods and `MolWt` by two; `NumRotatableBonds` and `AromaticProportion` by none. The other consistently chosen descriptors (`MolMR`, `LabuteASA`, `Chi0v`, `Chi1v`, `HeavyAtomMolWt`: three methods each) all describe molecular *size* in different ways, so they are strongly redundant with each other and with MolWt. The F-test and ExtraTrees rankings are very similar (four of their top five coincide); RFE with Ridge picks a more complementary kind of descriptor (partial charges, fingerprint densities).
# * *Selection inside the cross-validation loop* (the selector is refitted in every fold; the cleaner and the scaler were fitted beforehand on the whole training set, which is unsupervised and has a negligible effect). The CV error falls from 1.137 with one descriptor to 0.939 with four, 0.887 with 30 and 0.669 with 150; all 198 give 0.664. There is no plateau: many weakly informative descriptors each add a little. The best k below "all" is 150, within the fold-to-fold spread (about 0.05-0.06) of the full set.
# * *Test set* (Ridge, alpha = 10, the same model in every row). The four ESOL descriptors give 1.141; the top 10 by F-test 1.041, by mutual information 1.100, by RFE 0.928, by ExtraTrees 0.934; 150 descriptors 0.707 and all 198 0.731. The top 10 by F-test are worse than the top 10 by RFE because they are near-duplicates of each other: *ten redundant features carry less than ten complementary ones*. Ranking features one by one is not choosing the best set.
# * *PCA.* 51 / 66 / 96 components retain 90 / 95 / 99 % of the variance of the 198 standardised descriptors: the table has a much lower effective dimension than 198. PC1 (21 % of the variance) is a size axis (largest loadings: NumValenceElectrons, Chi0, HeavyAtomCount, Chi1). Regression on the first components improves steadily (test RMSE 1.356 with 2, 0.970 with 10, 0.791 with 80) but never beats the descriptors themselves (0.731 with all 198): PCA is unsupervised, and the directions of largest *variance* are not necessarily those most related to logS.
#
# **Take-away.** For a linear model the gain does not come from using few features but from keeping many and **regularising** (Ridge). Feature selection is still useful when a small, interpretable model is wanted: the top 10 by RFE already reduce the error of the 4-descriptor model from 1.141 to 0.928.

# %% [markdown]
# ## 9. Resampling: how do we estimate performance?
#
# The course compares four ways of estimating how well a model will do on unseen data: a single **hold-out** split, **k-fold** cross-validation,
# **leave-one-out** (LOOCV) and **repeated random splits** (`ShuffleSplit`). We use them on the *training set* with the simple 4-descriptor linear model;
# the real test set stays locked until the very end.

# %%
pipe4 = Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])

# 9a. one hold-out split depends on the random seed: repeat it 40 times with different seeds
ho = []
for seed in range(40):
    Xa, Xb, ya, yb = train_test_split(Xtr4, ytr, test_size=0.33, random_state=seed)
    ho.append(rmse(yb, clone(pipe4).fit(Xa, ya).predict(Xb)))
ho = np.array(ho)
print("single hold-out (67/33) RMSE over 40 seeds: mean %.3f, sd %.3f, min %.3f, max %.3f" % (ho.mean(), ho.std(), ho.min(), ho.max()))

# 9b. the same with 10-fold CV, but changing the shuffling seed
kf_means = np.array([-cross_val_score(clone(pipe4), Xtr4, ytr, cv=KFold(10, shuffle=True, random_state=s),
                                      scoring="neg_root_mean_squared_error").mean() for s in range(40)])
print("10-fold CV mean RMSE over 40 shuffling seeds: mean %.3f, sd %.3f, min %.3f, max %.3f" % (kf_means.mean(), kf_means.std(), kf_means.min(), kf_means.max()))

# %%
raw_scores = cross_val_score(clone(pipe4), Xtr4, ytr, cv=cv10, scoring="neg_root_mean_squared_error")
print("scikit-learn scorers follow 'bigger is better', so errors come back NEGATIVE:", raw_scores[:3].round(3), "... -> we flip the sign")

def cv_summary(name, cv):
    t0 = time.time()
    if isinstance(cv, LeaveOneOut):          # one molecule per fold: RMSE has to be computed over all predictions
        pred_loo = cross_val_predict(clone(pipe4), Xtr4, ytr, cv=cv)
        return {"method": name, "n fits": len(ytr), "RMSE mean": rmse(ytr, pred_loo), "RMSE sd over folds": np.nan, "seconds": time.time() - t0}
    s = -cross_val_score(clone(pipe4), Xtr4, ytr, cv=cv, scoring="neg_root_mean_squared_error")
    return {"method": name, "n fits": len(s), "RMSE mean": s.mean(), "RMSE sd over folds": s.std(), "seconds": time.time() - t0}

methods = [("hold-out 67/33 (seed 0)", None)] + [(f"{k}-fold", KFold(k, shuffle=True, random_state=SEED)) for k in (3, 5, 10, 20)] + \
          [("ShuffleSplit 100 x 20%", ShuffleSplit(100, test_size=0.2, random_state=SEED)), ("LOOCV", LeaveOneOut())]
rs_rows = []
for name, cv in methods:
    if cv is None:
        rs_rows.append({"method": name, "n fits": 1, "RMSE mean": ho[0], "RMSE sd over folds": np.nan, "seconds": 0.0})
    else:
        rs_rows.append(cv_summary(name, cv))
rs_table = pd.DataFrame(rs_rows).set_index("method").round(3)
rs_table

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].hist(ho, bins=12, color=ORANGE, alpha=0.8, edgecolor="white", label="single hold-out (40 seeds)")
axes[0].hist(kf_means, bins=12, color=BLUE, alpha=0.8, edgecolor="white", label="10-fold CV mean (40 seeds)")
axes[0].set(xlabel="estimated RMSE of logS", ylabel="count", title="Seed lottery: hold-out vs 10-fold CV"); axes[0].legend()
axes[1].errorbar(range(len(rs_table)), rs_table["RMSE mean"], yerr=rs_table["RMSE sd over folds"].fillna(0), fmt="o", color=BLUE, capsize=4)
axes[1].set_xticks(range(len(rs_table))); axes[1].set_xticklabels(rs_table.index, rotation=30, ha="right")
axes[1].set(ylabel="estimated RMSE (mean ± sd over folds)", title="Same model, different resampling schemes")
fig.tight_layout(); save_fig(fig, "10_resampling.png")

# %% [markdown]
# **What we see.**
#
# * **The seed lottery.** The same 4-descriptor model, evaluated with one 67/33 hold-out, gets a different RMSE for every random seed: over 40 seeds the mean is 0.979 but the values range from 0.845 to 1.106 (sd 0.052). With one split we could report "0.85" or "1.11" for the same model, depending on the draw. The mean of a 10-fold cross-validation, repeated for the same 40 seeds, stays between 0.974 and 0.986 (sd 0.003): 17 times less seed-dependent, because every molecule is used once for testing and the fold scores are averaged.
# * **All schemes agree on the level** (0.974-0.993); they differ in cost and in pessimism. Fewer folds mean less training data in each fold and a slightly more pessimistic estimate (3-fold 0.993, 10-fold 0.981, 20-fold 0.975), and the fold-to-fold sd grows with the number of folds (0.013 -> 0.122) because the folds get small (45 molecules for 20 folds). LOOCV (0.983) needs 893 fits: 1.2 s against 0.017 s for 10-fold CV in our run, about 70 times more, for no practical gain. This is the lecturer's rule: *if in doubt, 10-fold*.
# * The sd over folds (about 0.08) is the spread of the score *between folds*; it is not the uncertainty of the mean.
#
# **Question.** Why would the hold-out estimates in the left plot be centred on the same value as the cross-validation, yet be so much more spread out?

# %% [markdown]
# ## 10. Performance metrics
#
# From here on we work with **all** the descriptors again, through a scikit-learn `Pipeline` (clean -> scale -> model): the pipeline is `fit` inside every
# cross-validation fold, so cleaning and scaling statistics are always learned from the training part of the fold only (no leakage).
# We first show the **regression** metrics of the course (MAE, MSE/RMSE, R²) and then the **classification** metrics, on the question
# *"is the molecule poorly soluble (logS < -4)?"*.

# %%
Xdf_tr = X_all.iloc[tr_r].reset_index(drop=True)          # training molecules, with column names
Xdf_te = X_all.iloc[te_r].reset_index(drop=True)
X4_tr, X4_te = Xdf_tr[ESOL4], Xdf_te[ESOL4]

def make_pipe(model):
    """clean -> standardize -> model, on all descriptors"""
    return Pipeline([("clean", DescriptorCleaner()), ("scale", StandardScaler()), ("model", model)])

def make_pipe4(model):
    """standardize -> model, on the 4 ESOL descriptors"""
    return Pipeline([("scale", StandardScaler()), ("model", model)])

# %% [markdown]
# ### 10a. Regression metrics (10-fold CV on the training set)

# %%
scorers = {"MAE": "neg_mean_absolute_error", "MSE": "neg_mean_squared_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}
cands = {"4-descriptor linear": (make_pipe4(LinearRegression()), X4_tr), "Ridge (alpha=10), all descriptors": (make_pipe(Ridge(alpha=10)), Xdf_tr)}
raw_rows, rep_rows = [], []
for name, (pipe, Xm) in cands.items():
    raw, rep = {"model": name}, {"model": name}
    for sname, sc in scorers.items():
        s = cross_val_score(pipe, Xm, ytr, cv=cv10, scoring=sc)
        raw[sname] = s.mean()                                   # what scikit-learn returns ("bigger is better")
        s_rep = s if sname == "R2" else -s                      # what we report (sign restored)
        rep[sname] = f"{s_rep.mean():.3f} ({s_rep.std():.3f})"
    raw_rows.append(raw); rep_rows.append(rep)
print("raw scikit-learn output (mean over folds): losses are NEGATIVE")
display(pd.DataFrame(raw_rows).set_index("model").round(3))
print("reported with the sign restored, mean (sd over folds)")
display(pd.DataFrame(rep_rows).set_index("model"))

# %%
# out-of-fold predictions: every training molecule is predicted by a model that never saw it
oof = {name: cross_val_predict(pipe, Xm, ytr, cv=cv10) for name, (pipe, Xm) in cands.items()}
for name, p_ in oof.items():
    print("%-36s pooled out-of-fold  RMSE %.3f  MAE %.3f  R2 %.3f" % (name, rmse(ytr, p_), mean_absolute_error(ytr, p_), r2_score(ytr, p_)))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (name, p_) in zip(axes[:2], oof.items()):
    ax.scatter(ytr, p_, s=10, alpha=0.5, color=BLUE); lim = [-12, 3]; ax.plot(lim, lim, "--", color=GREY); ax.set(xlim=lim, ylim=lim, xlabel="measured logS", ylabel="out-of-fold prediction", title=f"{name}\nR² = {r2_score(ytr, p_):.2f}, RMSE = {rmse(ytr, p_):.2f}")
bins = pd.cut(ytr, [-12, -8, -6, -4, -2, 0, 3]); bias = pd.DataFrame({"bin": bins, "resid": ytr - oof["Ridge (alpha=10), all descriptors"]}).groupby("bin", observed=True)["resid"].agg(["mean", "count"])
axes[2].bar(range(len(bias)), bias["mean"], color=[BLUE if v > 0 else RED for v in bias["mean"]]); axes[2].set_xticks(range(len(bias))); axes[2].set_xticklabels([f"{i}\n(n={n})" for i, n in zip(bias.index.astype(str), bias["count"])], fontsize=8)
axes[2].axhline(0, color="black", lw=0.8); axes[2].set(ylabel="mean residual (measured - predicted)", title="Ridge: bias per solubility range")
fig.tight_layout(); save_fig(fig, "11_regression_metrics.png")
print("mean residual per measured-logS range (out-of-fold, Ridge):"); print(bias.round(2).T.to_string())
print("note: sqrt(mean of fold MSEs) = %.3f  but  mean of fold RMSEs = %.3f  (they differ slightly, because sqrt is not linear)" % (
    np.sqrt(-cross_val_score(cands["4-descriptor linear"][0], X4_tr, ytr, cv=cv10, scoring="neg_mean_squared_error").mean()),
    -cross_val_score(cands["4-descriptor linear"][0], X4_tr, ytr, cv=cv10, scoring="neg_root_mean_squared_error").mean()))

# %% [markdown]
# **What we see.**
#
# * scikit-learn's scorers follow "bigger is better", so errors come back **negative** (`neg_mean_absolute_error` ...); we flip the sign before reporting.
# * The 4-descriptor linear model has MAE 0.761, RMSE 0.981 and R² 0.758; Ridge on all descriptors has MAE 0.495, RMSE 0.661 and R² 0.890. The standard deviation over folds is small relative to the gap between the two models.
# * RMSE is larger than MAE (0.981 vs. 0.761, ratio 1.29; 1.25 would be expected for Gaussian errors) because squaring gives more weight to the few large errors. The mean of the fold RMSEs (0.981) differs slightly from the RMSE of the pooled out-of-fold predictions (0.984), because the square root is not linear.
# * **The residuals are not unbiased across the range** (bottom right of figure 11). In the most insoluble molecules (logS < -8, n = 17) the Ridge model predicts on average 0.34 units *too soluble*; for the most soluble ones (logS > 0, n = 51) it predicts 0.46 too insoluble. Predictions are shrunk towards the mean, which is typical of regularised regression, and it affects exactly the extremes that a chemist cares about most. The bins at the extremes are small, so the exact values are uncertain, but the pattern (negative on the left, positive on the right) is consistent.

# %% [markdown]
# ### 10b. Classification metrics: is the molecule poorly soluble?
#
# The positive class is **poorly soluble** (logS < -4), the minority class (about 30 %), and the one a medicinal chemist wants to catch.
# Accuracy alone is misleading on an unbalanced problem (a model that always says "soluble" is right ~70 % of the time), so we report it
# together with log-loss, ROC-AUC and PR-AUC (average precision, whose chance level is the prevalence of the positive class).

# %%
y_poor = 1 - y_cls
ytr_c, yte_c = y_poor[tr_r], y_poor[te_r]
skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
logit = make_pipe(LogisticRegression(C=0.1, max_iter=5000))
dummy_c = make_pipe(DummyClassifier(strategy="prior"))

rows = []
for mname, mdl in [("always 'soluble' (prior)", dummy_c), ("logistic regression", logit)]:
    row = {"model": mname}
    for sname, sc in {"accuracy": "accuracy", "log-loss": "neg_log_loss", "ROC AUC": "roc_auc", "PR AUC": "average_precision"}.items():
        s = cross_val_score(mdl, Xdf_tr, ytr_c, cv=skf, scoring=sc)
        s = -s if sname == "log-loss" else s
        row[sname] = f"{s.mean():.3f} ({s.std():.3f})"
    rows.append(row)
print("positive class (poorly soluble) share in the training set: %.3f" % ytr_c.mean())
pd.DataFrame(rows).set_index("model")

# %%
# the confusion matrix, two ways (the course's Exercise 2): (1) hold-out split inside the training set, (2) cross_val_predict over the whole training set
Xa, Xb, ya, yb = train_test_split(Xdf_tr, ytr_c, test_size=0.33, random_state=SEED, stratify=ytr_c)
cm1 = confusion_matrix(yb, clone(logit).fit(Xa, ya).predict(Xb))
pred_cv = cross_val_predict(logit, Xdf_tr, ytr_c, cv=skf)
cm2 = confusion_matrix(ytr_c, pred_cv)
print("matrix 1 (hold-out, %d molecules):\n%s\nmatrix 2 (cross_val_predict, %d molecules):\n%s" % (cm1.sum(), cm1, cm2.sum(), cm2))
print("\nthe counts are not comparable (different number of molecules), the row-normalized rates are:")
print("matrix 1 recall: soluble %.3f, poorly soluble %.3f | matrix 2 recall: soluble %.3f, poorly soluble %.3f" %
      (cm1[0, 0] / cm1[0].sum(), cm1[1, 1] / cm1[1].sum(), cm2[0, 0] / cm2[0].sum(), cm2[1, 1] / cm2[1].sum()))

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
for ax, cm, t in zip(axes, (cm1, cm2), ("hold-out inside training set", "cross_val_predict (10-fold)")):
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd", cbar=False, ax=ax, xticklabels=["soluble", "poorly"], yticklabels=["soluble", "poorly"])
    ax.set(xlabel="predicted", ylabel="actual", title=t)
fig.tight_layout(); save_fig(fig, "12_confusion_matrices.png")
print(classification_report(ytr_c, pred_cv, target_names=["soluble", "poorly soluble"], digits=3))

# %%
# ROC and precision-recall curves from the out-of-fold probabilities
proba = cross_val_predict(logit, Xdf_tr, ytr_c, cv=skf, method="predict_proba")[:, 1]
fpr, tpr, _ = roc_curve(ytr_c, proba); prec, rec, thr = precision_recall_curve(ytr_c, proba)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
axes[0].plot(fpr, tpr, color=BLUE, label=f"AUC = {roc_auc_score(ytr_c, proba):.3f}"); axes[0].plot([0, 1], [0, 1], "--", color=GREY, label="chance"); axes[0].set(xlabel="false positive rate", ylabel="true positive rate (recall)", title="ROC curve"); axes[0].legend()
axes[1].plot(rec, prec, color=ORANGE, label=f"AP = {average_precision_score(ytr_c, proba):.3f}"); axes[1].axhline(ytr_c.mean(), ls="--", color=GREY, label=f"chance = {ytr_c.mean():.2f}"); axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall curve"); axes[1].legend()
fig.tight_layout(); save_fig(fig, "13_roc_pr.png")

# %% [markdown]
# **What we see.**
#
# * The "always soluble" baseline reaches an accuracy of 0.699, a log-loss of 0.612, a ROC-AUC of 0.5 and a PR-AUC of 0.301 (the prevalence of poorly soluble molecules). Logistic regression: accuracy 0.894, log-loss 0.225, ROC-AUC 0.965, PR-AUC 0.924. The model is 19.5 points better than the baseline in accuracy; ROC-AUC and PR-AUC tell the same story without depending on a threshold.
# * **Exercise 2 of the course: two confusion matrices.** The hold-out inside the training set (295 molecules) gives [[194, 12], [14, 75]]; `cross_val_predict` (893 molecules, every molecule predicted once by a model that did not see it) gives [[587, 37], [58, 211]]. The counts cannot be compared (different numbers of molecules), the row-normalised rates can: recall of the soluble class is 0.942 and 0.941; recall of the poorly soluble class is 0.843 and 0.784. The second number comes from 269 positives, the first from only 89, where the standard error of a recall of 0.84 is about 0.04: the difference between 0.843 and 0.784 is not a real one, it is sampling noise of the small hold-out.
# * The **cost of the errors is not symmetric**. For poorly soluble molecules precision is 0.851 and recall 0.784 (F1 0.816): 58 of the 269 poorly soluble molecules (22 %) are called soluble. In a screening setting these are the expensive mistakes, and the threshold can be lowered to catch more of them at the price of more false alarms (the precision-recall curve, right).

# %% [markdown]
# ## 11. Comparing algorithms with one test harness
#
# The course recipe: every algorithm is evaluated **in the same way on the same data** - same cross-validation splits (same seed), same metric - and then compared
# on the mean, the spread and the distribution of the fold scores. We build the harness twice: for regression (RMSE of logS) and for classification (the six
# classifiers of the course, plus a random forest and a dummy baseline).

# %%
reg_models = [
    ("Mean (dummy)",          DummyRegressor(),                                                     "esol"),
    ("Linear, 4 ESOL",        LinearRegression(),                                                   "esol"),
    ("OLS, all descr.",       LinearRegression(),                                                   "all"),
    ("Ridge",                 Ridge(alpha=10),                                                      "all"),
    ("Lasso",                 Lasso(alpha=0.02, max_iter=20000),                                    "all"),
    ("ElasticNet",            ElasticNet(alpha=0.02, l1_ratio=0.5, max_iter=20000),                 "all"),
    ("KNN (k=5)",             KNeighborsRegressor(5),                                               "all"),
    ("CART",                  DecisionTreeRegressor(random_state=SEED),                             "all"),
    ("SVR (RBF)",             SVR(C=3.0),                                                           "all"),
    ("Random forest",         RandomForestRegressor(300, max_features=0.33, random_state=SEED, n_jobs=2), "all"),
    ("Extra trees",           ExtraTreesRegressor(300, max_features=0.33, random_state=SEED, n_jobs=2),   "all"),
]
reg_results, reg_times = {}, {}
for name, model, which in reg_models:
    pipe, Xm = (make_pipe4(model), X4_tr) if which == "esol" else (make_pipe(model), Xdf_tr)
    t0 = time.time()
    reg_results[name] = -cross_val_score(pipe, Xm, ytr, cv=cv10, scoring="neg_root_mean_squared_error")      # same cv10 object -> same folds for everybody
    reg_times[name] = time.time() - t0
    print("%-18s RMSE %6.3f (%5.3f)   %5.1fs" % (name, reg_results[name].mean(), reg_results[name].std(), reg_times[name]))

# %%
order = sorted(reg_results, key=lambda k: reg_results[k].mean())
fig, ax = plt.subplots(figsize=(11, 4.3))
bp = ax.boxplot([reg_results[k] for k in order], tick_labels=order, patch_artist=True, medianprops=dict(color="black"))
for patch, k in zip(bp["boxes"], order):
    patch.set_facecolor(BLUE if k not in ("Mean (dummy)", "OLS, all descr.") else GREY); patch.set_alpha(0.55)
ax.set_ylim(0.4, 2.6); ax.set_ylabel("10-fold CV RMSE of logS"); ax.set_title("Regression: algorithm comparison (same folds for all; lower is better)")
ax.tick_params(axis="x", rotation=25); ax.text(0.01, 0.97, f"OLS on all descriptors is off the chart: mean RMSE {reg_results['OLS, all descr.'].mean():.1f}", transform=ax.transAxes, va="top", color=RED, fontsize=9)
fig.tight_layout(); save_fig(fig, "14_regression_comparison.png")

# paired comparison: the folds are identical, so we can test fold-by-fold differences against the best model
best = order[0]
paired = pd.DataFrame([{"model": k, "mean RMSE": reg_results[k].mean(), "sd": reg_results[k].std(), "mean diff vs best": (reg_results[k] - reg_results[best]).mean(),
                        "folds where best wins": int((reg_results[k] > reg_results[best]).sum()), "Wilcoxon p": wilcoxon(reg_results[k], reg_results[best]).pvalue if k != best else np.nan,
                        "seconds": reg_times[k]} for k in order]).set_index("model").round(3)
paired

# %%
clf_models = [
    ("Dummy",  DummyClassifier(strategy="prior")),
    ("LR",     LogisticRegression(C=0.1, max_iter=5000)),
    ("LDA",    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),     # shrinkage: the descriptors are strongly collinear, plain LDA is unstable
    ("KNN",    KNeighborsClassifier()),
    ("CART",   DecisionTreeClassifier(random_state=SEED)),
    ("NB",     GaussianNB()),
    ("SVM",    SVC()),
    ("RF",     RandomForestClassifier(300, random_state=SEED, n_jobs=2)),
]
clf_scoring = {"accuracy": "accuracy", "roc_auc": "roc_auc", "pr_auc": "average_precision"}
clf_res = {}
for name, model in clf_models:
    cvres = cross_validate(make_pipe(model), Xdf_tr, ytr_c, cv=skf, scoring=clf_scoring)        # same stratified folds for all
    clf_res[name] = {k: cvres[f"test_{k}"] for k in clf_scoring}
clf_table = pd.DataFrame({m: {k: f"{v.mean():.3f} ({v.std():.3f})" for k, v in r.items()} for m, r in clf_res.items()}).T
clf_table

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, k, t in zip(axes, clf_scoring, ("accuracy", "ROC AUC", "PR AUC (average precision)")):
    ax.boxplot([clf_res[m][k] for m in clf_res], tick_labels=list(clf_res), patch_artist=True, boxprops=dict(facecolor=AQUA, alpha=0.5), medianprops=dict(color="black"))
    ax.set_title(t)
fig.suptitle("Classification: algorithm comparison on 10 identical stratified folds", y=1.02); fig.tight_layout(); save_fig(fig, "15_classification_comparison.png")

# %% [markdown]
# **What we see - regression** (10-fold CV, identical folds for all).
#
# * Three tiers. (i) Extra trees 0.609, random forest 0.635, SVR 0.637, ElasticNet 0.653, Ridge 0.661 and Lasso 0.667 are within 0.06 of each other. (ii) KNN 0.867, CART 0.960 and the 4-descriptor linear model 0.981. (iii) The mean predictor 2.039, and **ordinary least squares on all descriptors, 1.797 with an sd of 1.53**: with 198 strongly collinear descriptors the plain least-squares solution is unstable and some folds are catastrophic (its box is cut off at the top of the figure). Ridge, the same model with a small penalty, gives 0.661: regularisation is what makes "use all the descriptors" work.
# * Is the winner really the winner? The paired Wilcoxon test over the 10 folds flags random forest (p = 0.010), Ridge and Lasso (p = 0.037) as different from Extra trees, but **not** SVR (p = 0.77) and ElasticNet (p = 0.13). Caution: the folds share training data, so their scores are not independent and the p-values are optimistic; we made ten comparisons without correcting for it; and with 10 folds the smallest possible p-value is 0.002. We read the table as *"the top four families are practically tied"*, and carry one representative of each family (Ridge, SVR, random forest, Extra trees) to the tuning step.
# * The cost is very different: about 0.1 s for Ridge, about 10 s for the random forest.
#
# **What we see - classification** (accuracy / ROC-AUC / PR-AUC).
#
# * Random forest is best (0.928 / 0.974 / 0.942), followed by logistic regression (0.894 / 0.965 / 0.924), SVM (0.889 / 0.962 / 0.923) and LDA (0.888 / 0.960 / 0.915). The nonlinear gain over the linear models is small (ROC-AUC 0.974 vs. 0.965, with fold sds of 0.011-0.014).
# * **Accuracy can hide a weak model**: CART has an accuracy of 0.878, almost the same as KNN (0.876), but its PR-AUC is 0.701 against 0.843. Gaussian naive Bayes is *below* the dummy baseline (accuracy 0.470 vs. 0.699): it assumes independent features, and 198 descriptors that are highly correlated violate that assumption badly, making its probabilities overconfident.

# %% [markdown]
# ## 12. Tuning, final model and honest evaluation
#
# ### 12a. The course's tuning exercise: grid search vs random search
#
# In the course, a grid `[1, 0.1, 0.01, 0.001]` is searched for Ridge's `alpha` and the optimum is "only among the values we typed". Random search can look
# in a continuous range - but which range, and which distribution? A **uniform(0, 1)** distribution assumes the optimum is below 1; a **log-uniform** one (equal
# probability per power of ten) is the natural choice for a parameter that can span several orders of magnitude.

# %%
ridge_pipe = make_pipe(Ridge())
def tune_report(name, search):
    t0 = time.time(); search.fit(Xdf_tr, ytr); dt = time.time() - t0
    n_fits = len(search.cv_results_["params"]) * cv10.get_n_splits()
    return {"search": name, "n fits": n_fits, "seconds": round(dt, 1), "best alpha": search.best_params_["model__alpha"], "CV RMSE": -search.best_score_}

scoring_r = "neg_root_mean_squared_error"
tuning = [
    tune_report("grid [1, .1, .01, .001] (the course's grid)", GridSearchCV(ridge_pipe, {"model__alpha": np.array([1., .1, .01, .001])}, cv=cv10, scoring=scoring_r)),
    tune_report("random uniform(0,1), 10 draws",   RandomizedSearchCV(ridge_pipe, {"model__alpha": uniform(0, 1)}, n_iter=10, cv=cv10, scoring=scoring_r, random_state=SEED)),
    tune_report("random uniform(0,1), 200 draws",  RandomizedSearchCV(ridge_pipe, {"model__alpha": uniform(0, 1)}, n_iter=200, cv=cv10, scoring=scoring_r, random_state=SEED)),
    tune_report("grid on a log scale 1e-3 ... 1e3 (13 values)", GridSearchCV(ridge_pipe, {"model__alpha": np.logspace(-3, 3, 13)}, cv=cv10, scoring=scoring_r)),
    tune_report("random log-uniform(1e-3, 1e3), 10 draws",  RandomizedSearchCV(ridge_pipe, {"model__alpha": loguniform(1e-3, 1e3)}, n_iter=10, cv=cv10, scoring=scoring_r, random_state=SEED)),
    tune_report("random log-uniform(1e-3, 1e3), 200 draws", RandomizedSearchCV(ridge_pipe, {"model__alpha": loguniform(1e-3, 1e3)}, n_iter=200, cv=cv10, scoring=scoring_r, random_state=SEED)),
]
tuning_table = pd.DataFrame(tuning).set_index("search")
tuning_table.round(4)

# %%
alphas_curve = np.logspace(-3, 3.5, 30)
curve_a = [(a, -cross_val_score(make_pipe(Ridge(alpha=a)), Xdf_tr, ytr, cv=cv10, scoring=scoring_r).mean()) for a in alphas_curve]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(*zip(*curve_a), color=BLUE, marker=".")
ax.axvspan(1e-3, 1, color=ORANGE, alpha=0.15, label="range explored by the course's grid / uniform(0,1)")
ax.set_xscale("log"); ax.set_xlabel("Ridge alpha"); ax.set_ylabel("10-fold CV RMSE"); ax.set_title("Ridge: error as a function of alpha"); ax.legend()
fig.tight_layout(); save_fig(fig, "16_ridge_alpha_curve.png")

# %% [markdown]
# **What we see (the course's tuning exercise, with a twist).**
#
# * The course's grid `[1, 0.1, 0.01, 0.001]` picks **alpha = 1.0, the largest value on the grid** (CV RMSE 0.7004). A random search with `uniform(0, 1)` picks the largest values it can draw as well (0.95 with 10 draws, 0.99 with 200 draws; RMSE 0.7016 and 0.7007). When the best value sits at the edge of the explored range, that is a sign that the optimum may lie *outside* it: the left plot shows that, in the shaded region, the error is still decreasing.
# * Searching on a **logarithmic scale** (a grid with 13 values from 1e-3 to 1e3, or a log-uniform distribution) finds alpha = 25-51 and a CV RMSE of 0.650-0.653, 7 % lower than the course's 0.700. Both searches end in the same flat valley (the error is within 0.01 of the minimum for alpha between about 15 and 150), so 10 random draws are as good as 200: random search is efficient when the objective is flat (100 fits, about a second, against 2000 fits, about half a minute).
# * **The lesson is about the search space, not the algorithm:** "best only among the typed values" is true of both grid and random search; the choice of range and of distribution (uniform or log-uniform) is a modelling decision. For a parameter that can span orders of magnitude (alpha, C, gamma) use a log scale and look whether the optimum is inside the range.
# * Caveat: these CV scores are measured on the data that were used to choose alpha, so they are slightly optimistic; the nested cross-validation in the next section quantifies by how much.

# %% [markdown]
# ### 12b. Tuning the candidates, and a fair evaluation
#
# The harness suggests which families deserve tuning. For each tuned model we use **only the training set** (5-fold CV inside `GridSearchCV` / `RandomizedSearchCV`); the test
# set is touched once, at the end. The search is a function, so that we can run it again on the scaffold split without leaking test-molecule information into the hyper-parameters.

# %%
def tune_models(Xtr_df, ytr_, cv, groups=None, seed=SEED):
    """returns {name: fitted search object}, tuned on the given training data only"""
    spaces = {
        "Ridge": (RandomizedSearchCV(make_pipe(Ridge()), {"model__alpha": loguniform(1e-1, 1e4)}, n_iter=30, cv=cv, scoring=scoring_r, random_state=seed)),
        "SVR":   (RandomizedSearchCV(make_pipe(SVR()), {"model__C": loguniform(0.3, 300), "model__gamma": loguniform(1e-4, 1e-1), "model__epsilon": uniform(0.01, 0.4)},
                                     n_iter=40, cv=cv, scoring=scoring_r, random_state=seed)),
        "Random forest": GridSearchCV(make_pipe(RandomForestRegressor(150, random_state=seed, n_jobs=2)),
                                      {"model__max_features": [0.33, 0.5], "model__min_samples_leaf": [1, 2]}, cv=cv, scoring=scoring_r),
        "Extra trees": GridSearchCV(make_pipe(ExtraTreesRegressor(150, random_state=seed, n_jobs=2)),
                                    {"model__max_features": [0.33, 0.5], "model__min_samples_leaf": [1, 2]}, cv=cv, scoring=scoring_r),
    }
    for name, s in spaces.items():
        s.fit(Xtr_df, ytr_, groups=groups) if groups is not None else s.fit(Xtr_df, ytr_)
    return spaces

cv5 = KFold(5, shuffle=True, random_state=SEED)
t0 = time.time()
tuned_random = tune_models(Xdf_tr, ytr, cv5)
print("tuning on the random split took %.0fs" % (time.time() - t0))
tuned_table = pd.DataFrame([{"model": n, "CV RMSE (5-fold, best setting)": -s.best_score_,
                             "best hyper-parameters": {k.replace("model__", ""): (round(v, 4) if isinstance(v, float) else v) for k, v in s.best_params_.items()}} for n, s in tuned_random.items()]).set_index("model")
tuned_table.round(3)

# %%
# nested cross-validation for the SVR: the CV score of the *best* setting is optimistic (we picked the best of 40); the outer folds judge the whole procedure
outer = KFold(5, shuffle=True, random_state=SEED + 1)
nested = -cross_val_score(RandomizedSearchCV(make_pipe(SVR()), {"model__C": loguniform(0.3, 300), "model__gamma": loguniform(1e-4, 1e-1), "model__epsilon": uniform(0.01, 0.4)},
                                             n_iter=20, cv=KFold(3, shuffle=True, random_state=SEED), scoring=scoring_r, random_state=SEED),
                          Xdf_tr, ytr, cv=outer, scoring=scoring_r)
print("SVR: best-setting CV RMSE %.3f  vs  nested-CV RMSE %.3f (sd %.3f over 5 outer folds)" % (-tuned_random["SVR"].best_score_, nested.mean(), nested.std()))

# %%
# the model ladder: from the dumbest baseline to the tuned models, on BOTH test sets
def bootstrap_rmse_ci(y_true, y_pred, n=2000, seed=0):
    rng = np.random.default_rng(seed); n_ = len(y_true)
    b = [rmse(y_true[i], y_pred[i]) for i in (rng.integers(0, n_, n_) for _ in range(n))]
    return np.percentile(b, [2.5, 97.5])

def ladder(train_idx, test_idx, tuned):
    Xtr_, Xte_ = X_all.iloc[train_idx].reset_index(drop=True), X_all.iloc[test_idx].reset_index(drop=True)
    ytr_, yte_ = y[train_idx], y[test_idx]
    preds = {
        "mean of the training set": np.full(len(yte_), ytr_.mean()),
        "Delaney 2004 equation (published coefficients)": add_bias(Xte_[ESOL4].values) @ delaney,
        "linear, 4 ESOL descriptors (refit)": make_pipe4(LinearRegression()).fit(Xtr_[ESOL4], ytr_).predict(Xte_[ESOL4]),
    }
    for name, s in tuned.items():
        preds[f"{name} (tuned), all descriptors"] = s.best_estimator_.predict(Xte_)       # GridSearchCV/RandomizedSearchCV refit the best model on the whole training set
    rows = []
    for name, p_ in preds.items():
        lo, hi = bootstrap_rmse_ci(yte_, p_)
        rows.append({"model": name, "RMSE": rmse(yte_, p_), "95% CI": f"{lo:.2f}-{hi:.2f}", "MAE": mean_absolute_error(yte_, p_), "R2": r2_score(yte_, p_)})
    return pd.DataFrame(rows).set_index("model"), preds

ladder_random, preds_random = ladder(tr_r, te_r, tuned_random)
ladder_random.round(3)

# %% [markdown]
# **What we see.**
#
# * *Tuning.* The best settings (5-fold CV on the training set) give RMSE 0.609 for SVR (C = 6.27, epsilon = 0.059, gamma = 0.0031), 0.615 for Extra trees, 0.644 for the random forest and 0.645 for Ridge (alpha = 42). **SVR wins by 0.006 over Extra trees, much less than the fold-to-fold sd (about 0.06-0.08): in practice a tie.** We select SVR because the rule *"select by cross-validation score on the training set"* was fixed before looking at the test set.
# * *Nested cross-validation* (hyper-parameters tuned inside every outer fold) gives 0.618 for SVR against 0.609 for the best setting: the optimism caused by choosing the best of many settings on the same folds is about 0.01, small but not zero.
# * *The test-set ladder* (224 test molecules, 95 % bootstrap CI): always predicting the training mean 2.288 (2.07-2.50); the published Delaney equation 1.198 (1.07-1.32); our refit of the 4-descriptor model 1.156 (1.02-1.29); Ridge 0.736; **SVR 0.700 (0.59-0.82, R² 0.906)**; random forest 0.683; Extra trees 0.666 (0.55-0.79).
# * The big step is from 4 to ~200 descriptors with a regularised or nonlinear model: from 1.156 to about 0.70, a reduction of about 40 %, with confidence intervals that do not overlap (0.59-0.82 for SVR, 1.02-1.29 for the 4-descriptor model). The differences *among* the four tuned models (0.666-0.736) are small compared with the width of the intervals (about +/-0.12). A paired bootstrap of the *differences* would be sharper (we did not compute it), but ranking Extra trees first on 224 molecules would at best be reading noise; **we do not switch to it after having seen the test results**.
# * The Delaney equation (published coefficients, nothing refitted) and our refit of the same four descriptors perform alike (1.198 vs. 1.156), so our pipeline reproduces the classical result.
#
# **Question.** The three-decimal RMSEs in the table are not three decimals of information: how wide is the interval of each of them, and what does this mean for choosing between Ridge and SVR?

# %% [markdown]
# ### 12c. The same ladder on a scaffold split
#
# Now the harder, more realistic question: how do the models do on molecules from **ring-system families they have never seen**? Everything is repeated
# from scratch on the scaffold split: tuning inside the training part with `GroupKFold` (a scaffold family never appears in both the fitting and the validation part of a fold),
# then one evaluation on the scaffold test set.

# %%
Xs_tr = X_all.iloc[tr_s].reset_index(drop=True)
t0 = time.time()
tuned_scaffold = tune_models(Xs_tr, y[tr_s], GroupKFold(5), groups=scaffolds[tr_s])
print("tuning on the scaffold split took %.0fs" % (time.time() - t0))
ladder_scaffold, preds_scaffold = ladder(tr_s, te_s, tuned_scaffold)

summary = pd.concat({"random split": ladder_random[["RMSE", "95% CI", "R2"]], "scaffold split": ladder_scaffold[["RMSE", "95% CI", "R2"]]}, axis=1)
summary.round(3).to_csv(RES / "ladder_random_vs_scaffold.csv")
summary.round(3)

# %%
# model selection uses ONLY the cross-validation score on the training set (never the test set)
final_name = max(tuned_random, key=lambda n: tuned_random[n].best_score_)
final_random = tuned_random[final_name].best_estimator_
print("selected by CV on the random-split training set:", final_name, "| CV RMSE %.3f" % -tuned_random[final_name].best_score_)

# how optimistic is a random CV compared with a scaffold-aware CV, for this very same model?
cv_random = -cross_val_score(clone(final_random), Xdf_tr, ytr, cv=KFold(5, shuffle=True, random_state=SEED), scoring=scoring_r)
cv_group = -cross_val_score(clone(final_random), Xdf_tr, ytr, cv=GroupKFold(5), groups=scaffolds[tr_r], scoring=scoring_r)
print("same model, same training molecules:  random 5-fold CV RMSE %.3f   |   scaffold-grouped 5-fold CV RMSE %.3f" % (cv_random.mean(), cv_group.mean()))

# %% [markdown]
# **What we see (scaffold split).**
#
# * The same procedure, repeated from scratch on the scaffold split (tuning with `GroupKFold`, so that a scaffold family is never in the fitting and in the validation part of a fold), gives test RMSEs of 0.610 (SVR), 0.653 (Ridge), 0.659 (Extra trees) and 0.678 (random forest); mean baseline 2.444, Delaney equation 1.246, 4-descriptor refit 1.145. **The ranking of the models changes between the two splits** (Extra trees is first on the random split, SVR on the scaffold split), another sign that the differences among the four are within noise.
# * **Do the models generalise worse to new scaffolds? The evidence points in two directions.** On the test sets, the RMSEs are *not* higher for the scaffold split (SVR 0.610 vs. 0.700, with overlapping intervals 0.51-0.71 and 0.59-0.82), but this test set is also shifted towards more soluble molecules (section 5) and has only 223 molecules. On the training set, for the very same model and the same 893 molecules, cross-validation with random folds gives RMSE 0.609 while cross-validation with scaffold-grouped folds gives **0.726** (19 % higher). This second comparison is paired and uses four times as many predictions, so we give it more weight: *random cross-validation is optimistic for new chemistry*.
# * A fair summary: on molecules of the kind found in ESOL expect an error of 0.6-0.75 logS units; for molecules with unfamiliar ring systems expect the upper end or worse.

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
key = f"{final_name} (tuned), all descriptors"
for ax, (title, yt, pr) in zip(axes, [("random split", yte, preds_random[key]), ("scaffold split", y[te_s], preds_scaffold[key])]):
    ax.scatter(yt, pr, s=14, alpha=0.7, color=BLUE, edgecolor="white", linewidth=0.4); lim = [-11, 2.5]; ax.plot(lim, lim, "--", color=GREY)
    ax.fill_between(lim, [l - 1 for l in lim], [l + 1 for l in lim], color=GREY, alpha=0.12, label="within 1 log unit")
    ax.set(xlim=lim, ylim=lim, xlabel="measured logS", ylabel="predicted logS", title=f"{final_name}, {title}\nRMSE {rmse(yt, pr):.2f}, R² {r2_score(yt, pr):.2f}, {100 * np.mean(np.abs(yt - pr) <= 1):.0f}% within 1 log unit"); ax.legend(loc="upper left")
fig.tight_layout(); save_fig(fig, "17_final_model_test.png")

# %%
# where does the final model fail? the 6 largest errors on the random test set
res_ = yte - preds_random[key]
worst = np.argsort(-np.abs(res_))[:6]
fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
for ax, i in zip(axes.ravel(), worst):
    ax.imshow(Draw.MolToImage(mols[te_r[i]], size=(340, 250))); ax.axis("off")
    ax.set_title(f"{df.name[te_r[i]][:30]}\nmeasured {yte[i]:.1f} | predicted {preds_random[key][i]:.1f}", fontsize=9)
fig.suptitle("Largest errors of the final model (random test set)")
has_P = np.array([m.HasSubstructMatch(Chem.MolFromSmarts("[#15]")) for m in mols])
print(f"phosphorus compounds: {has_P.mean():.1%} of all molecules, but {int(has_P[te_r[worst]].sum())} of the 6 largest errors")
fig.tight_layout(); save_fig(fig, "18_worst_predictions.png")

# %% [markdown]
# **What we see (figures 17 and 18).**
#
# * *Measured vs. predicted* (SVR): 89 % of the random-split test molecules and 91 % of the scaffold-split ones are within one logS unit of the measurement. The points follow the diagonal over the whole range; the outliers are a handful of molecules, on both sides.
# * *The largest errors.* Vamidothion (measured +1.1, predicted -2.5), tricresyl phosphate (-6.0 vs. -3.0), coumatetralyl (-2.8 vs. -5.1), stirofos (-4.5 vs. -2.2), antipyrene (+0.7 vs. -1.2) and mebendazole (-3.9 vs. -5.7). **Three of the six are phosphorus compounds, although only 3.8 % of all molecules contain phosphorus** (printed above): a chemical class that is rare in the training data and whose behaviour (phosphate esters, thiophosphates) is not captured by general-purpose descriptors. Experimental solubility can also depend on conditions that the descriptors do not know (ionisation and pH, crystal form), so some of these errors may be measurement-related rather than model-related; we did not investigate this further.
# * Looking at the worst cases is part of the evaluation: it tells us *where not to trust the model* before we apply it to a different library in Part C.

# %%
# applicability domain: is the error related to how similar a test molecule is to the training molecules?
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fps = [gen.GetFingerprint(m) for m in mols]
def max_similarity(test_idx, train_idx):
    tr_f = [fps[i] for i in train_idx]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fps[i], tr_f)) for i in test_idx])

ad_rows, ad_data = [], {}
for title, te_idx, tr_idx, pr in [("random split", te_r, tr_r, preds_random[key]), ("scaffold split", te_s, tr_s, preds_scaffold[key])]:
    sim = max_similarity(te_idx, tr_idx); err = np.abs(y[te_idx] - pr); ad_data[title] = (sim, err)
    rho, pval = spearmanr(sim, err)
    ad_rows.append({"test set": title, "median max-similarity to train": np.median(sim), "Spearman rho (similarity, |error|)": rho, "p-value": pval,
                    "MAE if sim >= 0.5": err[sim >= 0.5].mean() if (sim >= 0.5).any() else np.nan, "n": int((sim >= 0.5).sum()),
                    "MAE if sim < 0.5": err[sim < 0.5].mean(), "n ": int((sim < 0.5).sum())})
display(pd.DataFrame(ad_rows).set_index("test set").round(3))
fig, ax = plt.subplots(figsize=(6.5, 4))
for (title, (sim, err)), c in zip(ad_data.items(), (BLUE, ORANGE)):
    ax.scatter(sim, err, s=12, alpha=0.6, color=c, label=title)
ax.set(xlabel="Tanimoto similarity to the nearest training molecule", ylabel="|error| in logS", title="Applicability domain: error vs similarity to the training set"); ax.legend()
fig.tight_layout(); save_fig(fig, "19_applicability_domain.png")

# %% [markdown]
# **What we see (applicability domain).**
#
# * The further a test molecule is from the training set (Tanimoto similarity of its ECFP4 fingerprint to the nearest training molecule), the larger the error: Spearman rho = -0.19 (p = 0.006) on the random split and -0.30 (p < 0.001) on the scaffold split. The effect is moderate, not dramatic.
# * In practical terms: the mean absolute error is 0.38 (147 molecules) when the nearest training molecule has similarity >= 0.5 and 0.63 (77 molecules) below that, on the random split; 0.31 vs. 0.49 on the scaffold split. The error is about 1.6 times larger in both cases.
# * Similarity is a **guide, not a guarantee**: a few molecules with similarity 1.0 (identical fingerprints, which does not mean identical molecules) still have errors of 1.8-2.5, and many molecules with low similarity are predicted well.
# * This matters in Part C: the library we shall screen has a median similarity to the nearest ESOL molecule of only 0.25, so the solubility predictions there are extrapolations.
#
# ## Summary of Part A
#
# **What we did.** Followed the course checklist on a real chemistry problem: loading and cleaning the data at the molecule level, RDKit descriptors, EDA, descriptor cleaning, scaling, linear regression three ways (normal equation, scikit-learn, our gradient descent, all identical), feature selection and PCA, resampling schemes, regression and classification metrics, one test harness for 11 regressors and 8 classifiers, grid vs. random search, nested cross-validation, a final test with bootstrap confidence intervals and a scaffold split, and an applicability-domain analysis.
#
# **What we found.** A model on ~200 descriptors predicts the solubility of molecules similar to the data with an RMSE of about 0.7 logS units (R² 0.91; the classical 4-descriptor equation: 1.2). The choice among the best four algorithms is not resolved by the data. Random cross-validation is optimistic for new scaffolds. The errors are larger for molecules unlike the training set.
#
# **What's next.** Part B asks a different question with the same workflow: can we predict from the structure whether a molecule violates Lipinski's rule of five? (A classification problem with a trap and a heavy class imbalance.)

# %% [markdown]
# # PART B. Drug-likeness: Lipinski's rule of five as a classification problem
#
# **Lipinski's rule of five** says that an orally active drug candidate tends to have at most one of these violations: molecular weight > 500, logP > 5,
# more than 5 hydrogen-bond donors, more than 10 hydrogen-bond acceptors. The label *"violates the rule"* is a **deterministic formula** of four computed
# numbers - so there is a trap in this problem: if we feed those four numbers to a model, it just re-discovers the formula (data leakage, accuracy ~100 %, learning nothing).
# The honest machine-learning question is different: **can a model predict rule violation from the molecular structure alone** (atom and ring counts, substructure
# fingerprints), without being given MW, logP, HBD and HBA? We use the same workflow as in Part A, on a larger data set, with a classification target.
#
# ## 13. Data: a random sample of ZINC

# %%
ZINC_URL = "https://raw.githubusercontent.com/aspuru-guzik-group/chemical_vae/master/models/zinc_properties/250k_rndm_zinc_drugs_clean_3.csv"
zinc_raw = pd.read_csv(get_csv("250k_rndm_zinc_drugs_clean_3.csv", ZINC_URL))
zinc_raw["smiles"] = zinc_raw["smiles"].str.strip()
print("ZINC250k:", zinc_raw.shape, "| columns:", list(zinc_raw.columns))

N_ZINC = 30_000                                                     # a random 30k sample keeps every cell fast (a few seconds); the full 250k run is the same code
zinc = zinc_raw.sample(N_ZINC, random_state=SEED).reset_index(drop=True)
print("sample:", zinc.shape, "| duplicated SMILES in the sample:", int(zinc.smiles.duplicated().sum()))
zinc.head()

# %%
def lipinski_and_features(smiles_list):
    """for each SMILES: the four Lipinski quantities (labels), 8 structural counts, ECFP4 count fingerprint (1024 bits)"""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    prop, dense, fp, ok = [], [], [], []
    for s in smiles_list:
        m = Chem.MolFromSmiles(s)
        if m is None:
            ok.append(False); continue
        ok.append(True)
        sym = [a.GetSymbol() for a in m.GetAtoms()]
        prop.append((Descriptors.MolWt(m), Crippen.MolLogP(m), Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m), rdMolDescriptors.CalcTPSA(m)))
        dense.append((m.GetNumHeavyAtoms(), rdMolDescriptors.CalcNumRings(m), rdMolDescriptors.CalcNumAromaticRings(m), sym.count("N"), sym.count("O"), sym.count("S"),
                      sum(sym.count(h) for h in ("F", "Cl", "Br", "I")), rdMolDescriptors.CalcNumRotatableBonds(m)))
        fp.append(np.minimum(gen.GetCountFingerprintAsNumPy(m), 255).astype(np.uint8))
    P = pd.DataFrame(prop, columns=["MolWt", "MolLogP", "HBD", "HBA", "TPSA"])
    D = pd.DataFrame(dense, columns=["heavy_atoms", "rings", "aromatic_rings", "n_N", "n_O", "n_S", "n_halogen", "rot_bonds"])
    return np.array(ok), P, D, np.vstack(fp)

t0 = time.time()
ok, Lp, Dn, FP = cached("zinc30k_features", lambda: lipinski_and_features(zinc.smiles))
zinc = zinc[ok].reset_index(drop=True)
zmols = [Chem.MolFromSmiles(s) for s in zinc.smiles]
print(f"parsed {len(zinc)} molecules, {int((~ok).sum())} invalid; features computed/loaded in {time.time() - t0:.1f}s | dense {Dn.shape}, fingerprint {FP.shape}")

# %%
# the label: number of rule violations, and "violates the rule" (>= 1 violation)
viol = pd.DataFrame({"MW > 500": Lp.MolWt > 500, "logP > 5": Lp.MolLogP > 5, "HBD > 5": Lp.HBD > 5, "HBA > 10": Lp.HBA > 10})
n_viol = viol.sum(axis=1)
yb = (n_viol >= 1).astype(int).values
print("violation rate of each rule (%):\n", (100 * viol.mean()).round(2).to_string())
print("\nnumber of violations per molecule:\n", n_viol.value_counts().sort_index().to_string())
print("\nclass balance: %d compliant, %d violating (%.2f%% positive)" % ((yb == 0).sum(), (yb == 1).sum(), 100 * yb.mean()))
print("with the usual tolerance of ONE violation, %d of %d molecules would be compliant -> we use the strict label (any violation)" % ((n_viol <= 1).sum(), len(n_viol)))
print("RDKit logP vs the logP column shipped with ZINC: Pearson r = %.3f" % np.corrcoef(Lp.MolLogP, zinc.logP)[0, 1])

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
for ax, c, thr in zip(axes, ["MolWt", "MolLogP", "HBD", "HBA"], [500, 5, 5, 10]):
    ax.hist(Lp[c], bins=40, color=BLUE, edgecolor="white"); ax.axvline(thr, color=RED, ls="--", label=f"rule: {thr}"); ax.set_title(c); ax.legend()
fig.suptitle("The four Lipinski quantities in the ZINC sample", y=1.02); fig.tight_layout(); save_fig(fig, "20_lipinski_distributions.png")

# %% [markdown]
# **What we see.**
#
# * Only one of the four rules is ever violated: logP > 5 (1.61 % of the molecules, 484 of 30,000). MW > 500, HBD > 5 and HBA > 10 never happen: the ZINC250k collection was pre-filtered, and the histograms stop at or before the red lines (maximum MW 499.98, HBD 5, HBA 10).
# * The usual statement of the rule tolerates *one* violation ("at most one"). With that tolerance all 30,000 molecules comply and there would be nothing to predict, so we use the **strict label** "any violation".
# * RDKit's Crippen logP reproduces the logP column that ships with ZINC (r = 1.000): the label is a deterministic function of a quantity that we can compute exactly. Predicting it from the structure with a learned model is therefore not something one would do in practice; the value of this part is **methodological**: leakage, a 1.6 % positive class, PR-AUC, threshold choice, a scaffold split and a model-vs-baseline comparison with honest uncertainty.

# %% [markdown]
# ## 14. Features, the leakage trap, and the splits
#
# Three feature sets of increasing richness:
#
# * **leaky**: the four Lipinski quantities themselves (this is the formula - for demonstration only)
# * **8 structural counts**: heavy atoms, rings, aromatic rings, N, O, S, halogens, rotatable bonds
# * **ECFP4 count fingerprint** (1024 hashed substructure counts) plus the 8 counts

# %%
X_leak = Lp[["MolWt", "MolLogP", "HBD", "HBA"]].values
X_dense = Dn.values.astype(float)
X_fp = np.hstack([FP.astype(np.float32), X_dense.astype(np.float32)])

zscaf = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) or f"acyclic_{i}" for i, m in enumerate(zmols)]
idx_b = np.arange(len(zinc))
trb_r, teb_r = train_test_split(idx_b, test_size=0.2, random_state=SEED, stratify=yb)
trb_s, teb_s, _ = scaffold_split(zmols)
print("random split : train %d / test %d | positives %.2f%% / %.2f%%" % (len(trb_r), len(teb_r), 100 * yb[trb_r].mean(), 100 * yb[teb_r].mean()))
print("scaffold split: train %d / test %d | positives %.2f%% / %.2f%% | scaffolds shared: %d" % (len(trb_s), len(teb_s), 100 * yb[trb_s].mean(), 100 * yb[teb_s].mean(),
      len(set(np.array(zscaf)[trb_s]) & set(np.array(zscaf)[teb_s]))))

# %%
# 14a. the leakage demonstration: a tiny decision tree on the four defining quantities
leak = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(X_leak[trb_r], yb[trb_r])
p_leak = leak.predict_proba(X_leak[teb_r])[:, 1]
print("LEAKY model (given MW, logP, HBD, HBA): test accuracy %.4f, ROC AUC %.4f, PR AUC %.4f" % (accuracy_score(yb[teb_r], p_leak > 0.5), roc_auc_score(yb[teb_r], p_leak), average_precision_score(yb[teb_r], p_leak)))
print("-> it simply re-learned the thresholds: root splits at", [round(float(t), 1) for t in leak.tree_.threshold[:3]])

# %% [markdown]
# **What we see.** Given the four numbers that define the rule, a decision tree that is *allowed* four levels needs one: its root splits at logP = 5.0 (the other two printed thresholds, -2.0, are scikit-learn's marker for a leaf), and accuracy, ROC-AUC and PR-AUC are all exactly 1.0000. A perfect score is the signature of leakage, not of a good model: the model has been given the definition of the label. In the rest of Part B these four columns are never used as inputs.
#
# **Question.** Where else in Part A could a "too good to be true" score have come from (think of the cleaning and scaling steps)? How did we prevent it?

# %% [markdown]
# **What the label really is.** The ZINC library was pre-filtered for drug-likeness, so MW > 500, HBD > 5 and HBA > 10 *never* occur in it: in this data
# "violates Lipinski" means, in practice, **"Crippen logP > 5"** (1.6 % of the molecules). The task is therefore: *flag the too-lipophilic molecules from their structure alone*.
# It is also a textbook **unbalanced** problem: a model that says "compliant" for every molecule has 98.4 % accuracy.
#
# ## 15. Comparing classifiers on the structural counts
#
# Same harness as in Part A / the course: identical stratified folds for all algorithms, mean and spread of the fold scores. The metrics for an unbalanced problem are
# ROC-AUC and PR-AUC (average precision; chance level = prevalence = 1.6 %). The RBF-SVM of the course is replaced by `LinearSVC`: a kernel SVM scales quadratically
# with the 24,000 training molecules and would take minutes per fold.

# %%
skf5 = StratifiedKFold(5, shuffle=True, random_state=SEED)
Xd_tr, yb_tr = X_dense[trb_r], yb[trb_r]
b_models = [
    ("Dummy (prior)", DummyClassifier(strategy="prior")),
    ("LR",            LogisticRegression(max_iter=2000)),
    ("LDA",           LinearDiscriminantAnalysis()),
    ("KNN (k=15)",    KNeighborsClassifier(15)),
    ("CART (depth 6)", DecisionTreeClassifier(max_depth=6, random_state=SEED)),
    ("NB",            GaussianNB()),
    ("LinearSVC",     LinearSVC(max_iter=20000)),
    ("RF",            RandomForestClassifier(200, min_samples_leaf=3, random_state=SEED, n_jobs=2)),
    ("HGB",           HistGradientBoostingClassifier(random_state=SEED)),
]
b_scoring = {"accuracy": "accuracy", "ROC AUC": "roc_auc", "PR AUC": "average_precision"}
b_res = {}
for name, model in b_models:
    t0 = time.time()
    cvr = cross_validate(Pipeline([("scale", StandardScaler()), ("model", model)]), Xd_tr, yb_tr, cv=skf5, scoring=b_scoring)
    b_res[name] = {k: cvr[f"test_{k}"] for k in b_scoring}; b_res[name]["seconds"] = time.time() - t0
b_table = pd.DataFrame({m: {**{k: f"{v.mean():.3f} ({v.std():.3f})" for k, v in r.items() if k != "seconds"}, "seconds": round(r["seconds"], 1)} for m, r in b_res.items()}).T
b_table

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))
for ax, k in zip(axes, ("ROC AUC", "PR AUC")):
    ax.boxplot([b_res[m][k] for m in b_res], tick_labels=list(b_res), patch_artist=True, boxprops=dict(facecolor=AQUA, alpha=0.5), medianprops=dict(color="black"))
    ax.set_title(f"{k} on 5 identical stratified folds"); ax.tick_params(axis="x", rotation=25)
axes[1].axhline(yb_tr.mean(), ls="--", color=GREY); axes[1].text(0.6, yb_tr.mean() + 0.02, "chance = prevalence", color=GREY, fontsize=8)
fig.tight_layout(); save_fig(fig, "21_zinc_classifier_comparison.png")

# %% [markdown]
# **What we see (8 structural counts, 5 identical stratified folds).**
#
# * **Accuracy is useless here**: 0.984 for the dummy that always answers "compliant", and 0.984 for almost every model. Only the threshold-free metrics discriminate.
# * ROC-AUC: logistic regression and LinearSVC 0.955, LDA 0.953, random forest 0.942, boosting 0.941, naive Bayes 0.890, CART 0.874, KNN 0.821. PR-AUC (chance 0.016): LinearSVC 0.308, LR 0.306, LDA 0.293, RF 0.260, HGB 0.249, and 0.15 for KNN, CART and NB. The best models are about 19 times better than chance, but in absolute terms an average precision of 0.3 is modest.
# * The three linear models are tied (their fold sds are 0.05, the differences 0.01-0.02), and they beat the nonlinear ones. This is plausible: Crippen's logP is itself a *sum of atom-type contributions*, which a linear model on counts can approximate, whereas KNN, CART and NB do not exploit that additive structure.
# * Only 97 positive molecules per fold: the PR-AUC of a single fold is noisy (see the width of the boxes).

# %% [markdown]
# ## 16. Richer features, threshold choice and final test
#
# Structural counts are a strong start; the ECFP4 count fingerprint gives the model access to the substructures themselves. Because these models are slower, we use
# the *train / validation split* idea of the course (a hold-out inside the training set) instead of 5-fold CV. The decision threshold - the probability above which we flag a molecule -
# is chosen on the validation set (maximum F1), **not** at the default 0.5, and not on the test set.

# %%
Xa, Xv, ya, yv = train_test_split(X_fp[trb_r], yb[trb_r], test_size=0.25, random_state=SEED, stratify=yb[trb_r])
fp_models = {
    "LR (fingerprint + counts)":        Pipeline([("scale", StandardScaler()), ("m", LogisticRegression(C=0.05, max_iter=3000))]),
    "LinearSVC (fingerprint + counts)": Pipeline([("scale", StandardScaler()), ("m", LinearSVC(C=0.01, max_iter=20000))]),
    "RF (fingerprint + counts)":        RandomForestClassifier(200, min_samples_leaf=2, max_features="sqrt", random_state=SEED, n_jobs=2),
    "HGB (fingerprint + counts)":       HistGradientBoostingClassifier(random_state=SEED),
}
val_rows, val_scores = [], {}
for name, model in fp_models.items():
    t0 = time.time(); model.fit(Xa, ya)
    sc = model.predict_proba(Xv)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(Xv)
    val_scores[name] = sc
    val_rows.append({"model": name, "validation ROC AUC": roc_auc_score(yv, sc), "validation PR AUC": average_precision_score(yv, sc), "seconds": round(time.time() - t0, 1)})
val_table = pd.DataFrame(val_rows).set_index("model").round(3)
print("validation set: %d molecules, %d positives (chance PR AUC = %.3f)" % (len(yv), yv.sum(), yv.mean()))
val_table

# %%
best_fp = val_table["validation PR AUC"].idxmax()
sc = val_scores[best_fp]
prec, rec, thr = precision_recall_curve(yv, sc)
f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
thr_best = float(thr[np.argmax(f1)])
print("selected on validation PR-AUC:", best_fp, "| threshold maximizing validation F1: %.3f (F1 = %.3f)" % (thr_best, f1.max()))
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(rec, prec, color=ORANGE); ax.scatter(rec[np.argmax(f1)], prec[np.argmax(f1)], color=RED, zorder=3, label="max-F1 threshold"); ax.axhline(yv.mean(), ls="--", color=GREY, label="chance")
ax.set(xlabel="recall", ylabel="precision", title=f"Validation precision-recall curve: {best_fp}"); ax.legend()
fig.tight_layout(); save_fig(fig, "22_zinc_pr_curve.png")

# %%
# final fit on the WHOLE training set, one evaluation on the test set - for the random split and for the scaffold split.
# The threshold is chosen on a validation part of each training set (max F1), then the model is refitted on the full training set.
def score_of(m, X):
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)

def best_f1_threshold(y_true, score):
    prec, rec, thr = precision_recall_curve(y_true, score)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])

def run_split(model, X, train_idx, test_idx):
    a, v = train_test_split(train_idx, test_size=0.25, random_state=SEED, stratify=yb[train_idx])
    thr = best_f1_threshold(yb[v], score_of(clone(model).fit(X[a], yb[a]), X[v]))
    m = clone(model).fit(X[train_idx], yb[train_idx])
    return m, score_of(m, X[test_idx]), thr

def final_row(label, s, test_idx, thr):
    yt = yb[test_idx]; pred = (s >= thr).astype(int); tn, fp_, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
    rng = np.random.default_rng(0); n = len(yt)
    bs = [average_precision_score(yt[i], s[i]) for i in (rng.integers(0, n, n) for _ in range(300))]
    return {"model / split": label, "ROC AUC": roc_auc_score(yt, s), "PR AUC": average_precision_score(yt, s), "PR AUC 95% CI": "%.2f-%.2f" % tuple(np.percentile(bs, [2.5, 97.5])),
            "precision": tp / max(tp + fp_, 1), "recall": tp / max(tp + fn, 1), "F1": 2 * tp / max(2 * tp + fp_ + fn, 1), "accuracy": (tp + tn) / len(yt), "TP": tp, "FP": fp_, "FN": fn, "positives": int(yt.sum())}

# the 8-count model is the best probabilistic model of the cross-validation harness above (logistic regression)
count_model = Pipeline([("scale", StandardScaler()), ("m", LogisticRegression(max_iter=2000))])
rows, scores_b = [], {}
for split, (tr_i, te_i) in {"random": (trb_r, teb_r), "scaffold": (trb_s, teb_s)}.items():
    m_d, s_d, t_d = run_split(count_model, X_dense, tr_i, te_i)
    m_f, s_f, t_f = run_split(fp_models[best_fp], X_fp, tr_i, te_i)
    rows += [final_row(f"LR, 8 structural counts - {split}", s_d, te_i, t_d), final_row(f"{best_fp} - {split}", s_f, te_i, t_f)]
    scores_b[split] = {"counts": s_d, "fingerprint": s_f, "test_idx": te_i, "thr": (t_d, t_f)}
    if split == "random":
        rows.append(final_row("baseline: always 'compliant' - random", np.zeros(len(te_i)), te_i, 0.5))
final_b = pd.DataFrame(rows).set_index("model / split")
final_b.round(3).to_csv(RES / "zinc_lipinski_final_test.csv")
final_b.round(3)

# %% [markdown]
# **What we see.**
#
# * *Model selection (validation part of the training set, 6000 molecules with 97 positives).* With fingerprint counts added, logistic regression reaches PR-AUC 0.398, boosting 0.360, random forest 0.347 and LinearSVC 0.320. We select logistic regression on PR-AUC; boosting would have won on ROC-AUC (0.967): with a 1.6 % class the choice of metric changes the winner, and PR-AUC is the one that reflects what we care about. The decision threshold, 0.445, maximises F1 on the validation set, not on the test set and not the default 0.5.
# * *Final test, random split* (6000 molecules, 97 positives). Fingerprint model: PR-AUC **0.468** (95 % CI 0.38-0.56), ROC-AUC 0.957, precision 0.577, recall 0.423, F1 0.488 (41 true positives, 30 false positives, 56 missed). The same logistic regression on the 8 counts: PR-AUC 0.316 (0.23-0.43), F1 0.358. Chance is 0.016. Accuracy (0.986 vs. 0.982) barely moves while the baseline "always compliant" already has 0.984 and recall 0: accuracy cannot be used for this problem. The fingerprint gain is suggestive but the two intervals overlap; we did not compute a paired bootstrap.
# * *Final test, scaffold split* (90 positives). PR-AUC falls to **0.285** (0.20-0.38) for the fingerprint model and 0.216 (0.16-0.30) for the counts; the F1 values are practically equal (0.333 vs. 0.343) and ROC-AUC is even higher for the counts (0.949 vs. 0.941). On unseen ring systems the advantage of the fingerprint **mostly disappears**, which makes sense: substructures learned from the training scaffolds help less for new scaffolds. The threshold (0.445) comes from a random validation part of the training set and does not transfer: with the fingerprint model it yields 110 false positives for 40 true positives (precision 0.267).
# * ROC-AUC stays at 0.94-0.96 in all cases, while PR-AUC varies from 0.22 to 0.47: when positives are rare ROC-AUC flatters, because there are many easy negatives.
# * Bottom line: the best model catches 42 % of the violators and 42 % of its alarms are false (random split). It is a useful illustration, not a replacement for computing logP.

# %%
# what the model learned: permutation importance of the 8 structural counts (random split, logistic regression on the counts) and the relation with the label
from sklearn.inspection import permutation_importance
m_d_rand = clone(count_model).fit(X_dense[trb_r], yb[trb_r])
pi = permutation_importance(m_d_rand, X_dense[teb_r], yb[teb_r], scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=Dn.columns).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].barh(imp.index, imp.values, xerr=pd.Series(pi.importances_std, index=Dn.columns)[imp.index].values, color=BLUE); axes[0].set(xlabel="drop in PR AUC when the feature is shuffled", title="Permutation importance (test set)")
rate = pd.DataFrame({"aromatic_rings": Dn.aromatic_rings, "pos": yb}).groupby("aromatic_rings")["pos"].agg(["mean", "count"]); rate = rate[rate["count"] >= 30]
axes[1].bar(rate.index.astype(str), 100 * rate["mean"], color=ORANGE); axes[1].set(xlabel="number of aromatic rings", ylabel="% violating the rule (logP > 5)", title="Violation rate by aromatic ring count")
fig.tight_layout(); save_fig(fig, "23_zinc_importance.png")
print("permutation importance (drop in test PR AUC):", imp.round(3).to_dict())
print("standardized logistic-regression coefficients:", pd.Series(m_d_rand.named_steps["m"].coef_[0], index=Dn.columns).round(2).to_dict())
print("violation rate (%) by number of aromatic rings:", (100 * rate["mean"]).round(1).to_dict(), "| molecules:", rate["count"].to_dict())
print("Spearman correlation of each structural count with the Crippen logP:", {c: round(float(spearmanr(Dn[c], Lp.MolLogP)[0]), 2) for c in Dn.columns})

# %% [markdown]
# **What we see (what the model learned, 8-count logistic regression, random split).**
#
# * Permutation importance (drop in test PR-AUC when the feature is shuffled): heavy atoms 0.286, N count 0.189, O count 0.175, aromatic rings 0.154; sulfur, halogens, rotatable bonds and ring count (the latter overlaps with aromatic rings) are below 0.02.
# * The standardised coefficients have the signs of the chemistry of Crippen's logP: **size** (+2.47 per sd of heavy atoms) and **aromatic rings** (+1.18) push towards a violation, **polar atoms** (N -1.96, O -1.57) push away from it. Note that N and O have a weak *marginal* Spearman correlation with logP (-0.13, -0.04) but a strong *conditional* effect: bigger molecules also have more N and O, presumably masking it, and only holding the size fixed reveals that a polar atom replaces lipophilic ones. Marginal correlation is not a safe guide to importance.
# * The violation rate by number of aromatic rings rises sharply: 0.1 % for 0 or 1 rings, 1.0 % for 2, 3.7 % for 3, 10.6 % for 4 and 21.0 % for 5 (but only 100 such molecules). Even for 5 aromatic rings, four out of five molecules are compliant: no single count identifies a violator.
#
# ## Summary of Part B
#
# **What we did.** Turned Lipinski's rule of five into a classification problem; showed that giving the model the four defining quantities is leakage (a one-split tree scores 1.000); recognised that in this pre-filtered library the label means logP > 5 (1.6 % of the molecules); compared nine classifiers by cross-validation on structural counts; added fingerprint counts, selected the model and the threshold on a validation set, and tested once, on a random and on a scaffold split.
#
# **What we found.** From structure alone the best model reaches a PR-AUC of 0.47 on molecules like the training ones (chance 0.016) and 0.29 on new scaffolds, with large uncertainty. Accuracy is meaningless on this problem, and the fingerprint advantage over eight simple counts does not survive a scaffold split.
#
# **What's next.** Part C uses these tools for a drug-discovery question: the ADME profile of a library, and its distance to approved type 2 diabetes drugs.

# %% [markdown]
# # PART C. Screening for type 2 diabetes (T2DM) drug-discovery candidates
#
# Parts A and B built and validated models. Part C **uses** them. The question: *among the molecules of a drug-like library, which ones combine a
# favourable ADME / drug-likeness profile with structural similarity to approved T2DM drugs?* We combine:
#
# 1. a panel of **drug-likeness and ADME rules** (Lipinski, Veber, Egan, PAINS, QED, synthetic accessibility), and
# 2. the **aqueous-solubility model of Part A** (trained on ESOL, applied to the library, with an explicit applicability-domain warning), and
# 3. **Tanimoto similarity** to 21 approved antidiabetic drugs, whose usefulness we first *validate* (leave-one-drug-out and leave-class-out).
#
# This is a computational triage, not a discovery claim: similarity to a drug is a hypothesis to be tested by docking and assays, not evidence of activity.
#
# ## 17. The reference set: 21 approved antidiabetic drugs
#
# Entered by hand and **checked automatically**: molecular formula and molecular weight computed by RDKit from each SMILES must match the known values (a typo in a SMILES would show up here).
# Peptide drugs (insulin, GLP-1 agonists) are excluded: they are not small molecules.

# %%
REF = [  # name, class, SMILES, expected formula, expected molecular weight
    ("metformin",     "biguanide",            "CN(C)C(=N)N=C(N)N",                                                              "C4H11N5",       129.16),
    ("glibenclamide", "sulfonylurea",         "COc1ccc(Cl)cc1C(=O)NCCc1ccc(cc1)S(=O)(=O)NC(=O)NC1CCCCC1",                        "C23H28ClN3O5S", 494.00),
    ("glimepiride",   "sulfonylurea",         "CCC1=C(C)CN(C(=O)NCCc2ccc(cc2)S(=O)(=O)NC(=O)NC2CCC(C)CC2)C1=O",                  "C24H34N4O5S",   490.62),
    ("gliclazide",    "sulfonylurea",         "Cc1ccc(cc1)S(=O)(=O)NC(=O)NN1CC2CCCC2C1",                                          "C15H21N3O3S",   323.41),
    ("glipizide",     "sulfonylurea",         "Cc1cnc(cn1)C(=O)NCCc1ccc(cc1)S(=O)(=O)NC(=O)NC1CCCCC1",                           "C21H27N5O4S",   445.54),
    ("repaglinide",   "meglitinide",          "CCOc1cc(CC(=O)NC(CC(C)C)c2ccccc2N2CCCCC2)ccc1C(=O)O",                              "C27H36N2O4",    452.59),
    ("nateglinide",   "meglitinide",          "CC(C)C1CCC(CC1)C(=O)NC(Cc1ccccc1)C(=O)O",                                          "C19H27NO3",     317.43),
    ("pioglitazone",  "thiazolidinedione",    "CCc1ccc(CCOc2ccc(CC3SC(=O)NC3=O)cc2)nc1",                                          "C19H20N2O3S",   356.44),
    ("rosiglitazone", "thiazolidinedione",    "CN(CCOc1ccc(CC2SC(=O)NC2=O)cc1)c1ccccn1",                                          "C18H19N3O3S",   357.43),
    ("sitagliptin",   "DPP-4 inhibitor",      "NC(CC(=O)N1CCn2c(C1)nnc2C(F)(F)F)Cc1cc(F)c(F)cc1F",                                "C16H15F6N5O",   407.31),
    ("vildagliptin",  "DPP-4 inhibitor",      "N#CC1CCCN1C(=O)CNC12CC3CC(CC(O)(C3)C1)C2",                                         "C17H25N3O2",    303.40),
    ("saxagliptin",   "DPP-4 inhibitor",      "N#CC1CC2CC2N1C(=O)C(N)C12CC3CC(CC(O)(C3)C1)C2",                                    "C18H25N3O2",    315.41),
    ("linagliptin",   "DPP-4 inhibitor",      "CC#CCn1c(N2CCCC(N)C2)nc2c1c(=O)n(Cc1nc(C)c3ccccc3n1)c(=O)n2C",                     "C25H28N8O2",    472.54),
    ("alogliptin",    "DPP-4 inhibitor",      "Cn1c(=O)cc(N2CCCC(N)C2)n(Cc2ccccc2C#N)c1=O",                                       "C18H21N5O2",    339.39),
    ("canagliflozin", "SGLT2 inhibitor",      "Cc1ccc(cc1Cc1ccc(s1)-c1ccc(F)cc1)C1OC(CO)C(O)C(O)C1O",                             "C24H25FO5S",    444.52),
    ("dapagliflozin", "SGLT2 inhibitor",      "CCOc1ccc(Cc2cc(ccc2Cl)C2OC(CO)C(O)C(O)C2O)cc1",                                    "C21H25ClO6",    408.87),
    ("empagliflozin", "SGLT2 inhibitor",      "OCC1OC(C(O)C(O)C1O)c1ccc(Cl)c(Cc2ccc(OC3CCOC3)cc2)c1",                             "C23H27ClO7",    450.91),
    ("ertugliflozin", "SGLT2 inhibitor",      "CCOc1ccc(Cc2cc(ccc2Cl)C23OCC(CO)(O2)C(O)C(O)C3O)cc1",                              "C22H25ClO7",    436.89),
    ("acarbose",      "alpha-glucosidase inh.", "CC1C(C(C(C(O1)OC2C(OC(C(C2O)O)OC3C(OC(C(C3O)O)O)CO)CO)O)O)NC4C=C(C(C(C4O)O)O)CO", "C25H43NO18",    645.61),
    ("miglitol",      "alpha-glucosidase inh.", "OCCN1CC(O)C(O)C(O)C1CO",                                                          "C8H17NO5",      207.22),
    ("voglibose",     "alpha-glucosidase inh.", "OCC(CO)NC1CC(CO)(O)C(O)C(O)C1O",                                                  "C10H21NO7",     267.28),
]
ref = pd.DataFrame(REF, columns=["name", "drug_class", "smiles", "expected_formula", "expected_mw"])
ref["mol"] = [Chem.MolFromSmiles(s) for s in ref.smiles]
assert ref.mol.notna().all(), "a reference SMILES cannot be parsed"
ref["formula"] = [rdMolDescriptors.CalcMolFormula(m) for m in ref.mol]
ref["mw"] = [Descriptors.MolWt(m) for m in ref.mol]
ref["formula_ok"] = ref.formula == ref.expected_formula
ref["mw_ok"] = (ref.mw - ref.expected_mw).abs() < 0.1
print("reference drugs passing the formula check: %d / %d | molecular-weight check: %d / %d" % (ref.formula_ok.sum(), len(ref), ref.mw_ok.sum(), len(ref)))
ref[["name", "drug_class", "formula", "expected_formula", "mw", "expected_mw", "formula_ok", "mw_ok"]].round(2)

# %% [markdown]
# **What we see.** All 21 reference drugs pass both automatic checks: the molecular formula and the molecular weight computed by RDKit from the SMILES equal the known values. The classes have very different sizes: sulfonylureas 4, meglitinides 2, thiazolidinediones 2, DPP-4 inhibitors 5, SGLT2 inhibitors 4, alpha-glucosidase inhibitors 3 and a single biguanide (metformin). Classes with one or two members are hard to validate by "hiding a member" (section 19). The set is small and was assembled by hand, not extracted from a database; peptide drugs are out of scope.

# %% [markdown]
# ## 18. Preparing the library: neutralisation, ADME properties, solubility
#
# The ZINC SMILES are given in their *protonated* (charged) forms, e.g. `C[NH+]1CCC...`. For ADME-type properties and for comparing with the neutral drugs we first **neutralise**
# the molecules (otherwise a charged amine would look different from the same neutral amine in a drug). We then compute the property panel for every molecule.

# %%
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
uncharger = rdMolStandardize.Uncharger()

def neutral(m):
    try:
        return uncharger.uncharge(Chem.Mol(m))
    except Exception:
        return m

def library_panel(mols_):
    """properties for the rule panel: Lipinski quantities, TPSA, rotatable bonds, QED, PAINS alert"""
    p = FilterCatalogParams(); p.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS); pains = FilterCatalog(p)
    rows = [(Descriptors.MolWt(m), Crippen.MolLogP(m), Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m), rdMolDescriptors.CalcTPSA(m),
             rdMolDescriptors.CalcNumRotatableBonds(m), QED.qed(m), bool(pains.HasMatch(m))) for m in mols_]
    return pd.DataFrame(rows, columns=["MW", "logP", "HBD", "HBA", "TPSA", "RotB", "QED", "PAINS"])

t0 = time.time()
zn = [neutral(m) for m in zmols]
n_changed = sum(Chem.MolToSmiles(a) != Chem.MolToSmiles(b) for a, b in zip(zmols, zn))
panel = cached("zinc30k_panel", lambda: library_panel(zn))
panel["SAS"] = zinc["SAS"].values                                        # synthetic accessibility score shipped with ZINC (1 = easy ... 10 = hard)
print(f"{n_changed} of {len(zn)} library molecules were charged and have been neutralised | panel computed/loaded in {time.time() - t0:.0f}s")
panel.describe().round(2)

# %%
# the 218 descriptors of Part A for the neutral library molecules (cached: this is the slowest step of the notebook), and the solubility model
t0 = time.time()
Xz = cached("zinc30k_descriptors", lambda: featurize(zn))
print(f"library descriptors: {Xz.shape} in {time.time() - t0:.0f}s")
sol_model = clone(tuned_random[final_name].best_estimator_).fit(X_all, y)           # best hyper-parameters from Part A, refitted on ALL 1117 ESOL molecules
panel["logS_pred"] = sol_model.predict(Xz)

# applicability domain of the solubility model: similarity of each library molecule to its nearest ESOL molecule
gen2048 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
esol_fps = [gen2048.GetFingerprint(m) for m in mols]
zfps = [gen2048.GetFingerprint(m) for m in zn]
panel["sim_to_ESOL"] = [max(DataStructs.BulkTanimotoSimilarity(f, esol_fps)) for f in zfps]
print("predicted logS of the library: median %.2f (ESOL measured median %.2f) | median similarity to the nearest ESOL molecule: %.2f | %.1f%% of the library has similarity >= 0.5" %
      (panel.logS_pred.median(), np.median(y), panel.sim_to_ESOL.median(), 100 * (panel.sim_to_ESOL >= 0.5).mean()))

# %%
# the same panel for the 21 approved drugs: how many criteria would they pass?
ref_panel = library_panel([neutral(m) for m in ref.mol])
ref_panel["logS_pred"] = sol_model.predict(featurize([neutral(m) for m in ref.mol]))
ref_panel.index = ref.name

CRITERIA = {
    "Lipinski (no violation)":  lambda d: (d.MW <= 500) & (d.logP <= 5) & (d.HBD <= 5) & (d.HBA <= 10),
    "Veber (TPSA<=140, RotB<=10)": lambda d: (d.TPSA <= 140) & (d.RotB <= 10),
    "Egan (TPSA<=131.6, logP<=5.88)": lambda d: (d.TPSA <= 131.6) & (d.logP <= 5.88),
    "no PAINS alert":          lambda d: ~d.PAINS,
    "QED >= 0.5":              lambda d: d.QED >= 0.5,
    "predicted logS >= -5":    lambda d: d.logS_pred >= -5,
}
def apply_criteria(d):
    return pd.DataFrame({k: f(d) for k, f in CRITERIA.items()})

crit_lib = apply_criteria(panel); crit_ref = apply_criteria(ref_panel)
crit_lib["SAS <= 4.5 (easy synthesis)"] = panel.SAS <= 4.5
crit_ref["SAS <= 4.5 (easy synthesis)"] = np.nan                                 # SAS was supplied with ZINC only; not computed for the drugs
pass_rates = pd.DataFrame({"library (30k ZINC)": 100 * crit_lib.mean(), "21 approved T2DM drugs": 100 * crit_ref.mean()}).round(1)
pass_rates

# %% [markdown]
# **What we see.**
#
# * 8432 of the 30,000 library molecules (28 %) are charged in the ZINC file and have been neutralised, so that they can be compared with the neutral drugs.
# * The library is a typical drug-like collection: mean MW 332 (maximum 499.98), logP 2.8, TPSA 64, QED 0.74, synthetic accessibility 3.0 (scale 1 = easy, 10 = hard). It is larger and more lipophilic than the ESOL molecules (mean MW 204, logP 2.45).
# * **The solubility model is extrapolating.** The median predicted logS of the library is -3.78 (ESOL measured median -2.86) and the median similarity of a library molecule to its nearest ESOL molecule is only 0.25: just 0.4 % of the library has a similarity >= 0.5. In Part A the error was about 1.6 times larger for test molecules below that similarity (random split MAE 0.63 vs. 0.38, scaffold split 0.49 vs. 0.31); here almost the whole library is in that regime. The predicted logS is therefore used only as a coarse filter (logS >= -5), not as a quantitative statement.
# * **The rule-of-thumb filters are stricter than reality.** Of the 21 approved antidiabetics, 18 (85.7 %) pass Lipinski, 19 (90.5 %) pass Veber and Egan and only 15 (71.4 %) have QED >= 0.5, a lower pass rate than the library's (98.2 %, 99.9 %, 99.6 % and 92.8 %). Approved drugs include large or very polar molecules (acarbose, MW 646). The filters are *guidelines that define "favourable" here*, not a test that drugs pass: a filter funnel favours ordinary-looking molecules by construction.
# * No approved drug has a PAINS alert, while 3.6 % of the library has one.

# %% [markdown]
# ## 19. How similar is "similar"? Validating the T2DM-likeness score
#
# The T2DM-likeness of a molecule is its **maximum Tanimoto similarity** (Morgan radius 2, 2048 bits) to the 21 reference drugs. Before trusting it we ask two questions.
#
# * **Leave-one-drug-out**: hide one drug, score it by its similarity to the other 20, and compare with the library: does the hidden drug rank higher than a random library molecule?
#   The reported value is an AUC (1.0 = always ranks above a random library molecule, 0.5 = no better than chance).
# * **Leave-class-out**: hide a whole *class* (e.g. all gliflozins) and score its members against drugs of the *other* classes. This asks whether the score can recognise
#   a **new chemotype** - the thing a discovery project actually wants.

# %%
ref_fps = [gen2048.GetFingerprint(m) for m in [neutral(m) for m in ref.mol]]
S = np.array([DataStructs.BulkTanimotoSimilarity(f, ref_fps) for f in zfps])                 # library x drugs
D = np.array([DataStructs.BulkTanimotoSimilarity(f, ref_fps) for f in ref_fps])              # drugs x drugs
np.fill_diagonal(D, np.nan)

def rank_auc(score, background):
    return float((background < score).mean() + 0.5 * (background == score).mean())

classes = ref.drug_class.values
lodo, lco = [], []
for i in range(len(ref)):
    others = [j for j in range(len(ref)) if j != i]
    lodo.append(rank_auc(np.nanmax(D[i, others]), S[:, others].max(1)))
    others_c = [j for j in range(len(ref)) if classes[j] != classes[i]]
    lco.append(rank_auc(np.nanmax(D[i, others_c]), S[:, others_c].max(1)))
val = pd.DataFrame({"class": classes, "leave-one-drug-out AUC": lodo, "leave-class-out AUC": lco}, index=ref.name).round(3)
print("mean AUC  leave-one-drug-out: %.3f | leave-class-out: %.3f" % (np.mean(lodo), np.mean(lco)))
val

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
o = np.arange(len(ref)); w = 0.4
axes[0].bar(o - w / 2, val["leave-one-drug-out AUC"], w, color=BLUE, label="leave-one-drug-out"); axes[0].bar(o + w / 2, val["leave-class-out AUC"], w, color=ORANGE, label="leave-class-out")
axes[0].axhline(0.5, color=GREY, ls="--"); axes[0].set_xticks(o); axes[0].set_xticklabels(ref.name, rotation=70, ha="right", fontsize=8); axes[0].set_ylim(0, 1.25); axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0]); axes[0].set_ylabel("AUC vs the library"); axes[0].set_title("Does the similarity score recognise a hidden drug?"); axes[0].legend(loc="upper center", ncol=2)
for xo, vals in ((o - w / 2, val["leave-one-drug-out AUC"]), (o + w / 2, val["leave-class-out AUC"])):
    for x_, v_ in zip(xo, vals):
        if v_ < 0.03: axes[0].text(x_, 0.02, "0.00", rotation=90, fontsize=6, ha="center", va="bottom")   # a zero bar is invisible: label it
smax = S.max(1)
axes[1].hist(smax, bins=50, color=GREY, alpha=0.8, edgecolor="white"); axes[1].set(xlabel="maximum Tanimoto similarity to the 21 drugs", ylabel="library molecules", title="T2DM-likeness score of the 30k library molecules")
axes[1].axvline(np.quantile(smax, 0.99), color=RED, ls="--", label=f"99th percentile = {np.quantile(smax, 0.99):.2f}"); axes[1].legend()
fig.tight_layout(); save_fig(fig, "24_similarity_validation.png")

# %% [markdown]
# **What we see.**
#
# * **Hiding a drug whose analogues remain in the reference set works; otherwise the score fails.** The leave-one-drug-out AUC is 1.000 for the four sulfonylureas (0.997-1.000), the two glitazones and the four gliflozins, 0.998-0.999 for four of the five gliptins and 0.82-0.83 for the two glinides: the hidden drug is more similar to the other 20 drugs than almost every library molecule is. It fails for drugs without a close analogue: metformin (0.000), sitagliptin (0.149), miglitol (0.156) and voglibose (0.176); acarbose is in between (0.597). An AUC of 0.000 means that *every* library molecule is more similar to the other antidiabetics than metformin is: it is tiny, polar and unlike the rest. The mean of 0.797 is a mixture of "perfect" and "useless" cases, not a uniform 0.8.
# * **The harder question, leave-class-out, answers no.** The mean AUC is 0.376, *below* the 0.5 of a random score: a drug from a class that is absent from the reference set is, on average, *less* similar to the drugs of the other classes than a typical library molecule is. The best case is repaglinide (0.711); all five gliptins are below 0.3. So the maximum-Tanimoto score can find **analogues of known drugs**, but it cannot recognise a new chemotype.
# * The right panel shows the score over the library: it peaks around 0.18-0.2, its 99th percentile is 0.31 and its maximum is about 0.5: nothing in this sample is a close analogue of an approved drug.
#
# **Consequence.** A molecule is called a *candidate* if it is ADME-favourable **and** its similarity is above the library's 99th percentile (0.31). This points at the molecules of this library that are closest to known T2DM drugs; it is a hypothesis generator, not a prediction of activity.

# %% [markdown]
# ## 20. Candidates: ADME-favourable and similar to approved T2DM drugs

# %%
crit_cols = list(crit_lib.columns)
funnel = []
alive = np.ones(len(panel), bool)
for c in crit_cols:
    alive &= crit_lib[c].values
    funnel.append({"after criterion": c, "molecules left": int(alive.sum()), "% of library": round(100 * alive.mean(), 1)})
funnel = pd.DataFrame([{"after criterion": "start (30k ZINC sample)", "molecules left": len(panel), "% of library": 100.0}] + funnel)
funnel

# %%
panel["max_sim"] = S.max(1); panel["nearest_drug"] = ref.name.values[S.argmax(1)]; panel["nearest_class"] = ref.drug_class.values[S.argmax(1)]
panel["n_criteria_passed"] = crit_lib.sum(axis=1); panel["ADME_pass"] = crit_lib.all(axis=1)
panel["smiles_neutral"] = [Chem.MolToSmiles(m) for m in zn]
pool = panel[panel.ADME_pass]
cand = pool.sort_values("max_sim", ascending=False).head(15)
cols = ["smiles_neutral", "nearest_drug", "nearest_class", "max_sim", "QED", "SAS", "logS_pred", "sim_to_ESOL", "MW", "logP", "TPSA"]
cand[cols].round(2).to_csv(RES / "t2dm_top_candidates.csv")
print("ADME-favourable molecules: %d of %d (%.1f%%); of those, %d have max similarity >= %.2f (library 99th percentile)" %
      (len(pool), len(panel), 100 * len(pool) / len(panel), (pool.max_sim >= np.quantile(smax, 0.99)).sum(), np.quantile(smax, 0.99)))
cand[["nearest_drug", "nearest_class", "max_sim", "QED", "SAS", "logS_pred", "sim_to_ESOL", "MW", "logP"]].round(2)

# %%
top = cand.head(6)
legends, to_draw = [], []
for i, r in top.iterrows():
    to_draw += [zn[i], ref.mol[ref.name == r.nearest_drug].iloc[0]]
    legends += [f"library molecule #{i}\nsimilarity {r.max_sim:.2f}, QED {r.QED:.2f}", f"nearest drug: {r.nearest_drug}\n({r.nearest_class})"]
img = Draw.MolsToGridImage(to_draw, molsPerRow=4, subImgSize=(260, 200), legends=legends)
fig, ax = plt.subplots(figsize=(11.5, 7)); ax.imshow(img); ax.axis("off"); ax.set_title("Top candidates (left of each pair) and their nearest approved drug (right)")
fig.tight_layout(); save_fig(fig, "25_top_candidates.png")

# %%
# candidates per drug class: which part of the T2DM chemical space does the library cover?
by_class = pd.DataFrame({"library molecules whose nearest drug is of this class": panel.nearest_class.value_counts(),
                         "ADME-favourable ones with similarity >= 0.4": pool[pool.max_sim >= 0.4].nearest_class.value_counts()}).fillna(0).astype(int)
by_class

# %% [markdown]
# **What we see.**
#
# * **The funnel.** Of the 30,000 molecules, 29,462 pass Lipinski, 29,433 also Veber, 29,364 also Egan, 28,356 also have no PAINS alert, 26,674 also QED >= 0.5, 24,456 also a predicted logS >= -5 and 22,690 (75.6 %) are also easy to synthesise (SAS <= 4.5). The first three rules remove less than 2 % because ZINC was pre-filtered for drug-likeness; the attrition comes from solubility (2218 molecules), synthetic accessibility (1766), QED (1682) and PAINS (1008). The solubility step depends on the extrapolated model of Part A.
# * **The candidates.** 253 of the 22,690 ADME-favourable molecules have a maximum similarity >= 0.31. The top of the list: library molecule #17586 (similarity 0.47, QED 0.93; nearest drug rosiglitazone), #11144 (0.46; sitagliptin), #15069 (0.45; linagliptin); six of the top fifteen are nearest to nateglinide (0.38-0.44), the others to gliclazide, glibenclamide, repaglinide, alogliptin and vildagliptin.
# * **Reading the pairs (figure 25).** #17586 shares the thiazolidine-2,4-dione head group with rosiglitazone but has a different tail. #15069 shares a xanthine core and a piperidine with linagliptin but, as far as the drawing shows, lacks linagliptin's free primary amine, which as far as we know matters for binding to DPP-4. #21700 is a tolyl sulfonamide with a cycloalkyl amine: a simplified relative of gliclazide *without* the sulfonylurea group that characterises that class. #24602 and #12980 are carboxylic acids with a hydrophobic part, like nateglinide (but #12980 has a logP of -0.37). A Tanimoto similarity of 0.47 means shared substructures, not close analogy: **each one is a reason to test, not evidence of activity.**
# * **The nearest-class distribution reflects the library, not the biology.** 38 % of the library's molecules are nearest to a meglitinide (11,428), 31 % to a sulfonylurea (9367), 15 % to a gliptin (4563), 9 % to a glitazone (2674), 6 % to a gliflozin (1739), 0.7 % to an alpha-glucosidase inhibitor and 0.1 % to metformin. Amide- and sulfonamide-rich molecules are what combinatorial libraries are made of, and the small amide-rich glinides are "close" to many of them. Only 10 ADME-favourable molecules have a similarity >= 0.4 (meglitinide 5, sulfonylurea 2, DPP-4 2, glitazone 1) and none is nearest to a gliflozin, an alpha-glucosidase inhibitor or metformin: a drug-like screening library has almost no sugar-like (C-glycoside, polyol) molecules.
#
# ## Summary of Part C
#
# **What we did.** Built and automatically checked a reference set of 21 approved antidiabetics; neutralised and profiled 30,000 library molecules (Lipinski, Veber, Egan, PAINS, QED, synthetic accessibility, predicted solubility with an explicit applicability-domain warning); validated the similarity score before using it; and combined everything in a funnel and a ranked candidate list (`results/t2dm_top_candidates.csv`).
#
# **What we found.** 75.6 % of the library is ADME-favourable by our criteria, and 253 of those molecules lie in the top 1 % of similarity to an approved drug (best 0.47). The similarity score recognises analogues of known drugs (leave-one-drug-out AUC 0.80) but not new chemotypes (leave-class-out AUC 0.38), and the library has hardly any molecules similar to the sugar-like drugs.
#
# **What's next.** The natural continuation is structure-based: dock the best candidates against the targets of their nearest drugs (PPARgamma, DPP-4, SUR1 ...) and compare with the reference drugs docked the same way; then consider assays. Similarity and ADME filters decide what to test first, not what works.

# %% [markdown]
# ## Overall summary
#
# 1. **Solubility is predictable to about 0.7 log units from structure** (R² 0.91) with a regularised or nonlinear model on ~200 RDKit descriptors, against 1.2 for the classical four-descriptor equation and 2.3 for guessing the mean. The gain comes from using many descriptors **and** regularising, not from picking a few. Which of the four tuned algorithms is best is *not* resolved by 224 test molecules.
# 2. **How you validate decides what you believe.** One hold-out split gave 0.85 or 1.11 for the same model depending on the seed; 10-fold cross-validation removed that lottery. Scaffold-grouped cross-validation gave a 19 % larger error than random cross-validation for the same model, and the error is about 1.6 times larger for molecules unlike the training set.
# 3. **A perfect score can mean leakage.** Giving the model the four numbers that define Lipinski's rule gave accuracy 1.000 with a single split. In an unbalanced problem (1.6 % positives) accuracy is meaningless (0.984 for always "compliant"); PR-AUC and an explicit threshold chosen on validation data are needed, and the advantage of fingerprints over simple counts did not survive a scaffold split.
# 4. **A similarity search finds analogues, not new chemistry.** The 253 candidates of Part C are hypotheses (the best has a Tanimoto similarity of 0.47 to an approved drug), to be examined by docking and experiment.

# %% [markdown]
# ## Limitations - what the numbers do *not* say
#
# * **Small test sets.** 224 (random) and 223 (scaffold) molecules give RMSE confidence intervals of about +/-0.12: differences of 0.02-0.07 among the tuned models are within noise, and the ranking changes between the two splits. We did not compute paired bootstrap intervals for the differences. Everything is run with one seed (42); we did not repeat the splits.
# * **The scaffold test set is shifted** towards more soluble molecules (mean logS -2.57 vs. -3.17 in training), so its scores are not directly comparable with the random split. The only paired comparison of optimism (random vs. scaffold-grouped CV, 0.609 vs. 0.726) is on the training set.
# * **ESOL is small** (1117 molecules) and the library of Part C is far from it (median similarity 0.25): the solubility predictions there are extrapolations and only a coarse filter. The unsupervised cleaning and scaling of section 8's selection curve were fitted on the whole training set before the cross-validation (a minor leak, discussed there); the pipelines of sections 10-12 refit them in every fold.
# * **Part B's label is a known function** (Crippen logP > 5), on a pre-filtered library in which three of the four rules never occur; the part is a methodological exercise.
# * **Part C has no activity data.** Similarity to 21 hand-picked drugs, simple ADME rules of thumb (which several approved drugs themselves fail) and a 30,000-molecule sample of ZINC250k produce a hypothesis list, not evidence that any molecule lowers blood glucose. The reference set has one biguanide, two glinides and two glitazones: classes that small cannot be validated well.
# * **Multiple comparisons.** The paired Wilcoxon tests of section 11 are uncorrected and use non-independent folds; read them as a guide.

# %% [markdown]
# ## References
#
# * Delaney, J. S. (2004) ESOL: estimating aqueous solubility directly from molecular structure. *J. Chem. Inf. Comput. Sci.* 44, 1000-1005.
# * Lipinski, C. A. et al. (1997) Experimental and computational approaches to estimate solubility and permeability in drug discovery and development settings. *Adv. Drug Deliv. Rev.* 23, 3-25.
# * Veber, D. F. et al. (2002) Molecular properties that influence the oral bioavailability of drug candidates. *J. Med. Chem.* 45, 2615-2623.
# * Egan, W. J., Merz, K. M., Baldwin, J. J. (2000) Prediction of drug absorption using multivariate statistics. *J. Med. Chem.* 43, 3867-3877.
# * Baell, J. B., Holloway, G. A. (2010) New substructure filters for removal of pan assay interference compounds (PAINS). *J. Med. Chem.* 53, 2719-2740.
# * Bickerton, G. R. et al. (2012) Quantifying the chemical beauty of drugs (QED). *Nat. Chem.* 4, 90-98.
# * Ertl, P., Schuffenhauer, A. (2009) Estimation of synthetic accessibility score of drug-like molecules. *J. Cheminf.* 1, 8.
# * Wildman, S. A., Crippen, G. M. (1999) Prediction of physicochemical parameters by atomic contributions. *J. Chem. Inf. Comput. Sci.* 39, 868-873.
# * Bemis, G. W., Murcko, M. A. (1996) The properties of known drugs. 1. Molecular frameworks. *J. Med. Chem.* 39, 2887-2893.
# * Rogers, D., Hahn, M. (2010) Extended-connectivity fingerprints. *J. Chem. Inf. Model.* 50, 742-754.
# * Irwin, J. J., Shoichet, B. K. (2005) ZINC - a free database of commercially available compounds for virtual screening. *J. Chem. Inf. Model.* 45, 177-182. The 250k sample used here is the table distributed with Gomez-Bombarelli, R. et al. (2018) *ACS Cent. Sci.* 4, 268-276.
# * Pedregosa, F. et al. (2011) Scikit-learn: machine learning in Python. *J. Mach. Learn. Res.* 12, 2825-2830. RDKit: open-source cheminformatics, rdkit.org.
# * The lecture notebooks and slides of the course *Applied Machine Learning (Basic)*, D. Bonacorsi and L. Clissa.
