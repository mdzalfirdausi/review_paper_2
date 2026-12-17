# Beginner guide for `review_paper_2`

**Start with the published topic-overlap figure.** It uses the flow CSVs shown in your repository screenshot and gives a new user a quick way to confirm that Python and the plotting dependencies work. Then move on to LDA or BERTopic once the input data are available.

I checked the notebooks and scripts you supplied and successfully ran the overlap plot with the supplied matrices. It reported **691 patent overlaps** and **352 policy overlaps**. I could not verify the live GitHub checkout or run the full model-training pipeline.

## 1. Clone and set up Python

Open **PowerShell** on Windows. Install Git and Miniconda first if `git` or `conda` is unavailable. Then run:

```powershell
git clone https://github.com/mdzalfirdausi/review_paper_2.git
Set-Location review_paper_2

conda create --name review-opf python=3.11 pip -y
conda activate review-opf

python -m pip install pandas numpy matplotlib scipy statsmodels openpyxl jupyterlab ipykernel matplotlib-venn
python -m ipykernel install --user --name review-opf --display-name "Python (review-opf)"
```

Run the terminal commands below from the **repository root**, the folder containing `README.md`.

## 2. Run the topic-overlap figure

```powershell
python plot_opf_three_layer.py --data-dir . --out-dir output/quick_check
```

Open `output/quick_check/opf_three_layer_blocks.pdf`. This redraws the figure **from the existing topic-overlap counts** in `patent_flows.csv` and `policy_flows.csv`. It does not fit a topic model. Your copy of the script also produces a PNG.

## 3. Run the repository’s LDA notebooks

The LDA notebooks use Python for orchestration and call **R** for text preprocessing and model estimation. Install R, make sure `Rscript` is on your `PATH`, and run:

```powershell
Rscript --version
Rscript -e "install.packages(c('tm','SnowballC','slam','topicmodels'), repos='https://cloud.r-project.org')"
Rscript -e "library(tm); library(SnowballC); library(slam); library(topicmodels)"
```

Start JupyterLab from the repository root:

```powershell
python -m jupyterlab
```

Open the notebooks under `notebooks/`, select **Python (review-opf)** as the kernel, and run the cells from top to bottom. Use the branch that matches what you want to analyze:

| Goal | Notebook order | Required input files |
|---|---|---|
| **Clean the Scopus and Overton workbooks** | `1.data_prep.ipynb` | `data/scopus_full.xlsx` and `data/overton_full.xlsx`. The notebook writes the two `_full_clean.xlsx` files. |
| **Fit the Scopus–Overton LDA comparison described in the README** | `1.data_prep.ipynb` → `2.topic_modeling.ipynb` | `data/scopus_full_clean.xlsx` and `data/overton_full_clean.xlsx` for notebook 2. If you already have both cleaned workbooks, start there. |
| **Fit and analyze LDA for patent-cited and policy-cited publications** | `3.topic_modeling_patent_policy.ipynb` → `4.topic_analysis_patent_policy.ipynb` | `data/lda/lens_from_scopus_scholar.xlsx` and `data/lda/overton_from_scopus_scholar.xlsx`. Notebook 4 reads the model-selection outputs from notebook 3. |
| **Analyze the Scopus academic baseline and fit its LDA models** | `5.scopus_research_landscape.ipynb` | The `scopus_full.xlsx` path configured in the first cells, plus the two `data/lda/` workbooks above. |
| **Compare themes across all three perspectives** | `7.academic_patent_policy_theme_comparison.ipynb` | The academic and patent/policy LDA outputs. Update the hard-coded `PROJECT_DIR` near the top before running it. |

**Fix the R path before running the modeling cells.** The supplied notebooks contain machine-specific `RSCRIPT = Path(...)` settings. Search for `RSCRIPT =` and replace each hard-coded setting with:

```python
from pathlib import Path
from shutil import which

rscript_path = which("Rscript")
if rscript_path is None:
    raise RuntimeError("Rscript was not found on PATH. Install R and restart Jupyter.")
RSCRIPT = Path(rscript_path)
```

## 4. Try a small BERTopic run

The supplied README documents **R-based LDA**. I found the exported topic memberships and plotting code, but I couldn’t verify the **full BERTopic training and parameter-search scripts** from the files available here. The following is a standalone practice run on up to 500 Scopus abstracts. Use it to learn how to fit the model and inspect topics. Reproducing the manuscript’s BERTopic or hybrid results requires the original training scripts, exact corpus inputs, and saved configurations.

In the same Python environment:

```powershell
python -m pip install bertopic sentence-transformers
```

Create a new notebook in `notebooks/` and run:

```python
from pathlib import Path

import pandas as pd
from bertopic import BERTopic

repo = Path.cwd()
if repo.name == "notebooks":
    repo = repo.parent

source = repo / "data" / "scopus_full_clean.xlsx"
papers = pd.read_excel(source).dropna(subset=["Abstract"]).copy()
papers["Abstract"] = papers["Abstract"].astype(str).str.strip()
papers = papers.loc[papers["Abstract"].ne("")]

sample = papers.sample(n=min(500, len(papers)), random_state=42).copy()

model = BERTopic(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2",
    min_topic_size=10,
)
sample["BERTopic_topic"], _ = model.fit_transform(sample["Abstract"].tolist())

output = repo / "output" / "bertopic_demo"
output.mkdir(parents=True, exist_ok=True)
sample.to_csv(output / "document_topics.csv", index=False)
model.get_topic_info().to_csv(output / "topic_summary.csv", index=False)

display(model.get_topic_info().head(15))
```

The first run needs access to download the embedding model. BERTopic uses embeddings, dimensionality reduction, clustering, and c-TF-IDF to describe topics. **Topic `-1` is the outlier group.** [BERTopic latest documentation](https://bertopic.readthedocs.io/en/latest/index.html?utm_source=chatgpt.com)

## 5. Rebuild the citation figures and tables

Once you have the raw Scopus, Lens, and Overton exports, run these commands from the repository root. Replace the three example paths with your actual filenames.

```powershell
python build_opf_metadata_v3.py --root . `
    --scopus "data/path-to-scopus-export.xlsx" `
    --lens "data/path-to-lens-export.xlsx" `
    --overton "data/path-to-overton-export.csv"

python make_opf_figures_tables_v2.py --root .
```

The first command writes `output/opf_metadata/opf_publication_metadata.csv`. The second reads that file and writes figures, tables, and supporting data under `output/opf_hira_results_v2/`.

**What a new collaborator needs from you for exact reproduction** is the original exports or permitted analysis inputs, the saved queries and export dates, and the BERTopic training scripts and configurations used for the paper. In particular, record the **Scopus All fields query used for the patents and policy paper** with its export. That keeps the manuscript corpus traceable and distinguishes it from the separate `TITLE-ABS-KEY` search.
