"""Bank Marketing & Financial Data Analysis
- Engineered 4+ composite features from raw financial data
- Evaluated SVM and Logistic Regression using ROC-AUC, precision, recall, F1
- Identified top 3 behavior predictors via correlation analysis
- Matplotlib dashboards for class imbalance and model performance
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve)
import warnings
warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

# 1. Data - Kaggle (UCI Bank Marketing mirror), UCI direct fallback, synthetic last resort
# Primary Kaggle mirror (original UCI columns incl. balance):
# https://www.kaggle.com/datasets/abdelazizsami/bank-marketing -> bank-full.csv (45,211 rows)
KAGGLE_DATASET = "abdelazizsami/bank-marketing"
KAGGLE_FALLBACKS = ["sahistapatel96/bankadditionalfullcsv", "joseguzman/bank-marketing"]
# Preferred files: full/original-column files first; skip artificially balanced subsets
PREFERRED_FILES = ["bank-additional-full.csv", "bank-full.csv",
                   "bank-additional.csv", "bank.csv"]
UCI_ZIP_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip",
    "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip",
]
LOCAL_CANDIDATES = ["bank-additional-full.csv", "bank-additional.csv",
                    "bank-full.csv", "bank.csv", "data/bank-additional-full.csv"]

def _normalize_bank_df(raw):
    df = raw.copy()
    df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip().str.strip('"').str.strip("'")
    if "y" not in df.columns:
        raise ValueError(f"No 'y' column found. Columns: {list(df.columns)}")
    df["y"] = df["y"].str.lower().map({"yes": 1, "no": 0})
    if df["y"].isna().any():
        raise ValueError("Unexpected values in 'y' column")
    for c in ["age", "balance", "day", "duration", "campaign", "pdays", "previous",
              "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().reset_index(drop=True)
    return df

def _read_bank_csv(path):
    for sep in (";", ","):
        try:
            raw = pd.read_csv(path, sep=sep)
            if "y" in [str(c).strip().strip('"') for c in raw.columns] or raw.shape[1] > 2:
                if raw.shape[1] >= 10:
                    return _normalize_bank_df(raw)
        except Exception:
            continue
    return _normalize_bank_df(pd.read_csv(path, sep=";"))

def _synthetic_fallback(n_samples=15000):
    print("Using synthetic fallback data (UCI Bank Marketing style)")
    rng = np.random.default_rng(42)
    data = {
        "age": rng.normal(40, 12, n_samples).astype(int),
        "job": rng.choice(["admin.", "blue-collar", "entrepreneur", "housemaid",
                           "management", "retired", "self-employed", "services",
                           "student", "technician", "unemployed", "unknown"], n_samples),
        "marital": rng.choice(["married", "single", "divorced"], n_samples, p=[0.6, 0.3, 0.1]),
        "education": rng.choice(["primary", "secondary", "tertiary", "unknown"], n_samples, p=[0.2, 0.4, 0.3, 0.1]),
        "default": rng.choice(["no", "yes"], n_samples, p=[0.95, 0.05]),
        "balance": rng.normal(1500, 3000, n_samples),
        "housing": rng.choice(["no", "yes"], n_samples, p=[0.4, 0.6]),
        "loan": rng.choice(["no", "yes"], n_samples, p=[0.8, 0.2]),
        "contact": rng.choice(["cellular", "telephone", "unknown"], n_samples, p=[0.7, 0.2, 0.1]),
        "day": rng.integers(1, 31, n_samples),
        "month": rng.choice(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], n_samples),
        "duration": rng.exponential(250, n_samples).astype(int),
        "campaign": rng.poisson(2, n_samples) + 1,
        "pdays": rng.choice([-1] + list(range(1, 300)), n_samples, p=[0.8] + [0.2/299]*299),
        "previous": rng.poisson(0.5, n_samples),
        "poutcome": rng.choice(["unknown", "success", "failure", "other"], n_samples, p=[0.6, 0.15, 0.15, 0.1]),
    }
    age_s = pd.Series(data["age"]); bal_s = pd.Series(data["balance"])
    pout_s = pd.Series(data["poutcome"]); camp_s = pd.Series(data["campaign"])
    dur_s = pd.Series(data["duration"]); edu_s = pd.Series(data["education"])
    prob = (0.08 + (0.00006*bal_s).clip(-0.2, 0.4)
            + 0.35*(pout_s == "success").astype(int) + 0.10*(pout_s == "other").astype(int)
            + 0.15*(dur_s > 200).astype(int) + 0.10*(edu_s == "tertiary").astype(int)
            + 0.08*((age_s >= 30) & (age_s <= 45)).astype(int) - 0.08*(camp_s > 5).astype(int))
    data["y"] = rng.binomial(1, np.clip(prob, 0.02, 0.90))
    return pd.DataFrame(data), "synthetic-fallback"

def load_data():
    import os
    # a) local CSV (e.g. manually downloaded from Kaggle)
    for cand in LOCAL_CANDIDATES:
        if os.path.exists(cand):
            print(f"Loading local file: {cand}")
            return _read_bank_csv(cand), f"local:{cand}"
    # b) Kaggle via kagglehub (public datasets work without credentials)
    def _try_kaggle_dir(path, slug):
        csvs = []
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith(".csv") and "balanced" not in f:
                    csvs.append(os.path.join(root, f))
        csvs.sort(key=lambda p: (PREFERRED_FILES.index(os.path.basename(p))
                                 if os.path.basename(p) in PREFERRED_FILES else 99))
        for full in csvs:
            try:
                return _read_bank_csv(full), f"kaggle:{slug}/{os.path.basename(full)}"
            except Exception as e:
                print(f"Skipping {full}: {e}")
        return None
    try:
        import kagglehub
        for slug in [KAGGLE_DATASET] + KAGGLE_FALLBACKS:
            try:
                hit = _try_kaggle_dir(kagglehub.dataset_download(slug), slug)
                if hit:
                    return hit
            except Exception as e:
                print(f"Kaggle download failed for {slug} ({e})")
        print("All Kaggle mirrors failed; trying UCI direct URL...")
    except ImportError:
        print("kagglehub not installed; trying UCI direct URL...")
    # c) UCI direct download (same source data as the Kaggle mirror)
    import io, urllib.request, zipfile
    for url in UCI_ZIP_URLS:
        try:
            print(f"Downloading {url} ...")
            buf = io.BytesIO(urllib.request.urlopen(url, timeout=60).read())
            with zipfile.ZipFile(buf) as z:
                names = [n for n in z.namelist() if n.endswith("bank-additional-full.csv")]
                target = names[0] if names else [n for n in z.namelist() if n.endswith(".csv")][0]
                with z.open(target) as fh:
                    return _normalize_bank_df(pd.read_csv(fh, sep=";")), f"uci:{target}"
        except Exception as e:
            print(f"UCI URL failed ({e})")
    # d) synthetic fallback
    return _synthetic_fallback()

df, DATA_SOURCE = load_data()
if "balance" in df.columns:
    df["balance"] = pd.to_numeric(df["balance"], errors="coerce").round(2)
if "duration" in df.columns:
    df["duration"] = pd.to_numeric(df["duration"], errors="coerce").clip(0, 3000)
print(f"Data source: {DATA_SOURCE}")
print(f"Dataset shape: {df.shape}, Subscription rate: {df['y'].mean():.2%}")

# 2. Feature Engineering - 5 composite features
df_feat = df.copy()
if "balance" in df_feat.columns:  # original UCI columns
    df_feat["financial_health_score"] = ((df_feat["balance"]/10000).clip(-3,5)*0.4
        + (df_feat["housing"]=="no").astype(int)*0.2
        + (df_feat["loan"]=="no").astype(int)*0.2
        + (df_feat["default"]=="no").astype(int)*0.2)
else:  # some Kaggle mirrors drop balance; use loan/default/housing only
    df_feat["financial_health_score"] = ((df_feat["housing"]=="no").astype(int)*0.4
        + (df_feat["loan"]=="no").astype(int)*0.3
        + (df_feat["default"]=="no").astype(int)*0.3)
df_feat["engagement_intensity"] = (np.log1p(df_feat["campaign"])*0.3
    + (df_feat["duration"]/600).clip(0,5)*0.4 + np.log1p(df_feat["previous"])*0.3)
job_stability = df_feat["job"].map({"management":1.0,"admin.":0.9,"technician":0.8,"services":0.7,
    "self-employed":0.6,"entrepreneur":0.5,"blue-collar":0.6,"retired":0.4,"housemaid":0.5,
    "student":0.3,"unemployed":0.1,"unknown":0.3}).fillna(0.3)
edu_level = df_feat["education"].map({
    "tertiary":1.0,"university.degree":1.0,"professional.course":0.8,
    "secondary":0.6,"high.school":0.6,"primary":0.3,
    "basic.9y":0.3,"basic.6y":0.3,"basic.4y":0.3,
    "illiterate":0.1,"unknown":0.2}).fillna(0.3)
df_feat["clv_proxy"] = ((1-np.abs(df_feat["age"]-45)/65).clip(0,1)*0.3 + job_stability*0.4
    + edu_level*0.3)
df_feat["campaign_effectiveness"] = (((df_feat["poutcome"]=="success").astype(int)*1.0
    + (df_feat["poutcome"]=="other").astype(int)*0.3)
    * np.exp(-df_feat["pdays"].clip(0,365)/100))
df_feat["digital_engagement"] = ((df_feat["contact"]=="cellular").astype(int)*0.6
    + (df_feat["contact"]=="telephone").astype(int)*0.3 + (1/df_feat["campaign"]).clip(0,1)*0.4)
composite_features = ["financial_health_score","engagement_intensity","clv_proxy",
                      "campaign_effectiveness","digital_engagement"]
print("Composite features created:", composite_features)

# 3. Preprocess
# Note: 'duration' is known only after contact (mild target leakage) - kept as in
# most Bank Marketing tutorials, but treat its importance with caution.
cat_cols = ["job","marital","education","default","housing","loan","contact","month","poutcome"]
cat_cols = [c for c in cat_cols if c in df_feat.columns]
df_enc = df_feat.copy()
for col in cat_cols:
    df_enc[col] = LabelEncoder().fit_transform(df_enc[col].astype(str))
X = df_enc.drop("y", axis=1); y = df_enc["y"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# Cap training rows so SVM stays fast on the full 41k-row Kaggle file
if len(X_train) > 20000:
    X_train, _, y_train, _ = train_test_split(X_train, y_train, train_size=20000,
                                              random_state=42, stratify=y_train)
    print(f"Training capped at 20k rows for speed (test set: {len(X_test)} rows)")
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train); X_test_s = scaler.transform(X_test)

# 4. Models
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
lr.fit(X_train_s, y_train)
y_pred_lr, y_prob_lr = lr.predict(X_test_s), lr.predict_proba(X_test_s)[:,1]
svm = SVC(class_weight="balanced", random_state=42)  # no prob=True for speed; use decision fn
svm.fit(X_train_s, y_train)
y_pred_svm = svm.predict(X_test_s)
y_score_svm = svm.decision_function(X_test_s)

def ev(yt, yp, ys, name):
    return {"Model":name,"ROC-AUC":roc_auc_score(yt,ys),"Precision":precision_score(yt,yp),
            "Recall":recall_score(yt,yp),"F1-Score":f1_score(yt,yp)}
results_df = pd.DataFrame([ev(y_test,y_pred_lr,y_prob_lr,"Logistic Regression"),
                           ev(y_test,y_pred_svm,y_score_svm,"SVM")])
print(results_df.round(4).to_string(index=False))
results_df["data_source"] = DATA_SOURCE
results_df.to_csv("model_results.csv", index=False)

# 5. Top 3 predictors
corrs = {c: X[c].corr(y) for c in X.columns}
corr_df = pd.DataFrame(list(corrs.items()), columns=["Feature","Correlation"])
corr_df["Abs"] = corr_df["Correlation"].abs()
corr_df = corr_df.sort_values("Abs", ascending=False)
print("\nTop 10:\n", corr_df.head(10).round(4).to_string(index=False))
print("\nTOP 3:", corr_df.head(3)[["Feature","Correlation"]].values.tolist())

# 6. Dashboards
fig, axes = plt.subplots(2,2,figsize=(14,10))
fig.suptitle("Class Imbalance Analysis", fontsize=14, fontweight="bold")
cc = y.value_counts()
axes[0,0].bar(["No (0)","Yes (1)"], cc.values, color=["#ff6b6b","#4ecdc4"])
axes[0,0].set_title("Class Distribution"); axes[0,0].set_ylabel("Count")
bq_col = "balance" if "balance" in df_feat.columns else "duration"
df_feat["bq"] = pd.qcut(df_feat[bq_col],4,labels=["Q1","Q2","Q3","Q4"],duplicates="drop")
axes[0,1].bar(df_feat.groupby("bq",observed=True)["y"].mean().index.astype(str),
              df_feat.groupby("bq",observed=True)["y"].mean().values, color="steelblue")
axes[0,1].set_title(f"Subscription by {bq_col.title()} Quartile")
df_feat["ag"] = pd.cut(df_feat["age"],bins=[0,30,40,50,60,100],labels=["<30","30-40","40-50","50-60","60+"])
axes[1,0].bar(df_feat.groupby("ag",observed=True)["y"].mean().index.astype(str),
              df_feat.groupby("ag",observed=True)["y"].mean().values, color="coral")
axes[1,0].set_title("Subscription by Age Group")
cs = df_feat.groupby("campaign")["y"].mean().reset_index()
cs = cs[cs["campaign"]<=10]
axes[1,1].plot(cs["campaign"], cs["y"], "o-", color="purple")
axes[1,1].set_title("Subscription by Campaign Contacts"); axes[1,1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig("class_imbalance_dashboard.png", dpi=150); plt.close()

fig, axes = plt.subplots(2,2,figsize=(14,10))
fig.suptitle("Model Performance: LR vs SVM", fontsize=14, fontweight="bold")
fpr_lr,tpr_lr,_ = roc_curve(y_test,y_prob_lr); fpr_s,tpr_s,_ = roc_curve(y_test,y_score_svm)
axes[0,0].plot(fpr_lr,tpr_lr,label=f"LR AUC={roc_auc_score(y_test,y_prob_lr):.3f}")
axes[0,0].plot(fpr_s,tpr_s,label=f"SVM AUC={roc_auc_score(y_test,y_score_svm):.3f}")
axes[0,0].plot([0,1],[0,1],"k--"); axes[0,0].legend(); axes[0,0].set_title("ROC Curves"); axes[0,0].grid(alpha=0.3)
mets=["Precision","Recall","F1","AUC"]
lr_s=[precision_score(y_test,y_pred_lr),recall_score(y_test,y_pred_lr),f1_score(y_test,y_pred_lr),roc_auc_score(y_test,y_prob_lr)]
sv_s=[precision_score(y_test,y_pred_svm),recall_score(y_test,y_pred_svm),f1_score(y_test,y_pred_svm),roc_auc_score(y_test,y_score_svm)]
x=np.arange(4); axes[0,1].bar(x-0.2,lr_s,0.4,label="LR"); axes[0,1].bar(x+0.2,sv_s,0.4,label="SVM")
axes[0,1].set_xticks(x); axes[0,1].set_xticklabels(mets); axes[0,1].legend(); axes[0,1].set_title("Metrics")
sns.heatmap(confusion_matrix(y_test,y_pred_lr),annot=True,fmt="d",cmap="Blues",ax=axes[1,0])
axes[1,0].set_title("CM - LR")
sns.heatmap(confusion_matrix(y_test,y_pred_svm),annot=True,fmt="d",cmap="Reds",ax=axes[1,1])
axes[1,1].set_title("CM - SVM")
plt.tight_layout(); plt.savefig("model_performance_dashboard.png", dpi=150); plt.close()

fig, axes = plt.subplots(1,2,figsize=(14,5))
fig.suptitle("Feature Importance", fontsize=14, fontweight="bold")
lc = pd.DataFrame({"Feature":X.columns,"Coef":lr.coef_[0]})
lc["a"]=lc["Coef"].abs(); lc=lc.sort_values("a").tail(15)
axes[0].barh(lc["Feature"],lc["Coef"]); axes[0].set_title("Top 15 LR Coefficients"); axes[0].axvline(0,color="k",lw=0.5)
cc2 = corr_df[corr_df["Feature"].isin(composite_features)].sort_values("Correlation")
axes[1].barh(cc2["Feature"],cc2["Correlation"],color="green"); axes[1].set_title("Composite Feature Correlations")
plt.tight_layout(); plt.savefig("feature_importance_dashboard.png", dpi=150); plt.close()
print("\nSaved: class_imbalance_dashboard.png, model_performance_dashboard.png, feature_importance_dashboard.png, model_results.csv")
