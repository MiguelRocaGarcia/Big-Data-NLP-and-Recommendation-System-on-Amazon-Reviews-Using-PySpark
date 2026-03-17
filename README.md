## Big Data NLP and Recommendation System on Amazon Reviews Using PySpark

### Overview

End‑to‑end big data project on **20M+ Amazon 2023 reviews** in the **Cell Phones & Accessories** category, combining large‑scale ETL, NLP, and recommendation systems on cloud infrastructure. Raw review and metadata JSONL files are ingested from Hugging Face and stored in **Google Cloud Storage (GCS)**, then joined with **PySpark** into a single denormalized table. On top of this, we run distributed **EDA**, build an NLP‑enhanced classifier to predict **review verification status** (`verified_purchase`) using **Spark NLP** (Universal Sentence Encoder), **Spark MLlib**, and **XGBoost for Spark**, and experiment with **recommender systems** using **ALS collaborative filtering** and **FP‑Growth association rules**. All work is implemented in **Python Jupyter notebooks** on a **Spark/YARN cluster**, showcasing practical experience with large‑scale data processing, feature engineering, model training, and evaluation in a production‑like big data environment.

---

### Business Problem

Online marketplaces like Amazon host millions of product reviews that influence purchasing decisions. However:

- **Review trustworthiness** varies (unverified vs. verified purchases, extreme ratings, low helpfulness).
- **Product discovery** is difficult when customers must sift through huge catalogs and noisy feedback.
- **Scalable processing** is required to analyze this volume of text and interaction data.

This project addresses two main questions:

1. **Review authenticity / quality**: Can we model whether a review is from a verified purchase using review text and behavioral signals, as a proxy for trustworthiness?
2. **Product recommendation**: Given large‑scale user–item interactions, what recommendation approaches are feasible and effective on this dataset?

---

### Data

We work with the **Amazon Reviews 2023** dataset from the McAuley Lab on Hugging Face, focusing on:

- **Category**: `Cell_Phones_and_Accessories`
- **Sources**:
  - **Reviews JSONL** (`Cell_Phones_and_Accessories.jsonl`)
  - **Metadata JSONL** (`meta_Cell_Phones_and_Accessories.jsonl`)
- **Scale (after joining)**:
  - ~**1.29M** unique products (metadata)
  - ~**20.8M** reviews (cell phones + related electronics)
  - Combined raw size **> 5 GB** (course requirement exceeded by ~3x)

From these, we build a denormalized, analytics‑ready table with columns such as:

- Review‑level: `review_text`, `review_rating`, `helpful_vote`, `review_timestamp`, `review_title`, `verified_purchase`, `user_id`
- Product‑level: `product_id`, `product_title`, `product_avg_rating`, `product_description`, `product_category`, `number_of_product_ratings`, `store`, `price`

All large‑scale storage and intermediate artifacts are kept in **Google Cloud Storage (GCS)**.

---

### Architecture & Workflow

At a high level, the pipeline is:

1. **Data Ingestion** (`0. DownloadDataset2023.ipynb`)  
   Download selected Amazon Reviews 2023 JSONL files from Hugging Face and upload them to a GCS bucket.

2. **Data Engineering & Joining** (`1. JoinDatasets_CellPhones.ipynb`)  
   Use PySpark to read review and metadata JSONL from GCS, clean and cast fields, and join them into a single, denormalized table, saved back to GCS (CSV/Parquet) for downstream tasks.

3. **Exploratory Data Analysis** (`2. EDA.ipynb`)  
   Perform large‑scale EDA on the joined dataset to understand distributions, temporal patterns, and product‑level stats.

4. **Model Training – Review Authenticity** (`3. ModelTraining.ipynb`)  
   Build an NLP + tabular pipeline to predict `verified_purchase` using review text plus numeric/product features, leveraging Spark NLP and distributed ML.

5. **Recommendation Systems** (`4. Recommendation.ipynb`)  
   Train and evaluate collaborative filtering and association‑rule‑based recommenders on the same interaction data.

The notebooks are designed to be run in sequence but can also be used independently when the corresponding inputs (e.g., joined CSV) already exist.

---

### Notebooks & Steps

#### `0. DownloadDataset2023.ipynb` – Data Ingestion

- **Goal**: Fetch the required Amazon 2023 review and metadata files and stage them in cloud storage.
- **Key steps**:
  - Use `huggingface_hub.hf_hub_download` with  
    `repo_id = "McAuley-Lab/Amazon-Reviews-2023"`.
  - Download:
    - `raw/review_categories/Cell_Phones_and_Accessories.jsonl`
    - `raw/meta_categories/meta_Cell_Phones_and_Accessories.jsonl`
  - Upload the downloaded files to a GCS bucket  
    (`gs://msca-bdp-student-gcs/Group_11_final_project/amazon_reviews_2023`).
  - Clean up the local temporary directory to keep the compute environment lean.

- **Technologies**: Hugging Face Datasets, Python, Google Cloud Storage.

---

#### `1. JoinDatasets_CellPhones.ipynb` – Data Engineering & Join

- **Goal**: Build a **single, wide table** combining reviews with product metadata for cell phone–related products.
- **Key operations**:
  - Create a `SparkSession` with increased driver and executor memory; enable case sensitivity for JSON parsing.
  - Read multiple JSONL files from GCS:
    - Identify metadata files (`"meta_"` prefix) vs. review files.
    - For metadata:
      - Standardize column names: `images → product_images`, `title → product_title`.
      - Restrict to a curated set of metadata columns (category, title, ratings, description, price, etc.).
      - Cast all columns to string to avoid schema drift across files.
      - Union multiple metadata files if present.
    - For reviews:
      - Standardize column names: `images → review_images`, `title → review_title`.
      - Union all review shards into a single review DataFrame.
  - **Join** reviews and metadata on `parent_asin`:
    - Rename join key to `product_id`.
    - Normalize and rename core columns:
      - `rating → review_rating`
      - `text → review_text`
      - `average_rating → product_avg_rating`
      - `main_category → product_category`
      - `rating_number → number_of_product_ratings`
      - `timestamp → review_timestamp`
  - Drop high‑cardinality or unused nested fields (`bought_together`, `categories`, `details`, `product_images`, `review_images`, `product_videos`, etc.).
  - Persist the resulting joined dataset to GCS:
    - Headered CSV, using `repartition(1)` when a single file is needed for export.

- **Result**: A joined dataset of ~**20.8M rows** with review + product features, used by all later notebooks.  
- **Technologies**: PySpark SQL/DataFrames, GCS.

---

#### `2. EDA.ipynb` – Exploratory Data Analysis

- **Goal**: Understand the data at scale and validate join quality before modeling.
- **Typical analyses**:
  - Review rating distribution and comparison with `product_avg_rating`.
  - Counts of reviews and products by `product_category`, `store`, and time (`review_timestamp`).
  - Relationship between `helpful_vote` and review rating.
  - Coverage of `verified_purchase` vs. non‑verified reviews over time.
  - Product popularity distribution (`number_of_product_ratings`), long‑tail effects.
- **Outcome**:
  - Validation that the data satisfies project requirements (scale, completeness).
  - Identification of skew (e.g., heavy dominance of 4–5 star ratings, many products with few ratings).
  - Support for downstream modeling decisions (feature selection, need for balancing).

- **Technologies**: PySpark, Pandas (for summary tables and visualizations).

---

#### `3. ModelTraining.ipynb` – Review Authenticity Modeling

- **Prediction task**:  
  Binary classification of **`verified_purchase`** (1 = verified purchase, 0 = not verified) using:

  - **Text**: `review_text`
  - **Numeric features**: `review_rating`, `helpful_vote`, `product_avg_rating`, `number_of_product_ratings`

- **Main steps**:

  1. **Load & basic cleaning**
     - Read the joined CSV from GCS into Spark.
     - Coalesce partitions for efficient processing.
     - Convert:
       - `review_timestamp` from milliseconds since epoch to `timestamp`
       - `verified_purchase` from string to boolean → integer (label).
     - Filter to recent reviews (e.g., from 2021 onward) to focus on current behavior.
     - Select modeling columns and drop rows with missing values, resulting in ~**6.24M rows** for training.

  2. **Feature engineering**
     - Add `review_text_length` via a `SQLTransformer` (character length of the review).
     - Use **Universal Sentence Encoder (USE)** via Spark NLP:
       - `DocumentAssembler` → `UniversalSentenceEncoder` to compute dense embeddings of review text.
       - Save heavy USE embeddings to Parquet on GCS for re‑use (approx. 15 GB).
     - Standardize numeric features:
       - Assemble `['review_rating', 'helpful_vote', 'product_avg_rating', 'number_of_product_ratings']` into a vector.
       - Apply `StandardScaler` with mean and standard deviation.

  3. **Train/test split & balancing**
     - Random split into train (~95%) and test (~5%).
     - Address strong class imbalance (`verified_purchase` ~94–95% of reviews):
       - Oversample non‑verified reviews in the training set by duplicating them `MULTIPLY_BY = 5` times.

  4. **Evaluation helper**
     - Custom `pyspark_classification_report` to compute:
       - Per‑class precision, recall, F1
       - Overall accuracy and macro / weighted averages
       - Confusion matrix.

  5. **Models**

     - **Spark XGBoost (`SparkXGBClassifier`)**
       - Pipeline:
         - `EmbeddingsFinisher` → extract USE vectors.
         - SQL transform to fix vector shape (`finished_embeddings[0]`).
         - Concatenate standardized numeric features and embeddings into a single `features` vector.
         - Train XGBoost classifier with parameters such as `n_estimators=200`, `max_depth=6`, `learning_rate=0.05`.
       - Save model to GCS for later inference.

     - **Linear Support Vector Classifier (LinearSVC)**
       - Same feature pipeline (USE embeddings + scaled numeric features).
       - Train `LinearSVC` with `maxIter=100`, `regParam=0.05`.
       - Achieves **~94% accuracy** with:
         - High recall and precision for the majority class (verified),
         - Reasonable but lower performance for the minority class.
       - Model is saved to GCS.

     - **Spark NLP ClassifierDL**
       - Train a neural classifier on USE embeddings (subset: 25% of data due to memory constraints).
       - Trained over multiple epochs with ~1.8M examples and 2 classes.
       - Yields **~92% accuracy** with more balanced macro F1 than purely linear approaches.
       - Model is persisted to GCS.

- **Key takeaway**:  
  Distributed NLP + gradient boosting / linear models on millions of reviews is feasible using Spark NLP and Spark ML, and can effectively distinguish verified vs. non‑verified reviews as a proxy for review trustworthiness.

- **Technologies**: PySpark, Spark NLP, Spark MLlib, Spark XGBoost, Google Cloud Storage.

---

#### `4. Recommendation.ipynb` – Recommendation Systems

- **Goal**: Explore recommendation strategies on the same user–item interaction data, comparing:

  1. **Collaborative Filtering with ALS**
  2. **Association Rule Mining with FP‑Growth**

- **Preprocessing**:
  - Read the joined reviews from GCS.
  - Cast `review_timestamp` and derive time‑based features (`review_dayofweek`, `review_hour`, `review_month`, `review_day`).
  - Fill missing store names with `'unknown'`.
  - Drop rows with critical missing values (`helpful_vote`, `review_rating`, `review_text`, `product_title`, `user_id`, 
    `product_avg_rating`, `product_description`, `product_category`, `number_of_product_ratings`, `review_title`), and drop duplicates.
  - Build product frequency tables to inspect most‑reviewed products.

- **Collaborative Filtering (ALS)**:
  - Map `user_id` and `product_id` to integer indices (`user_idx`, `prod_idx`) for ALS.
  - Construct `ratings` with:
    - `userId`, `productId`, `rating` (float from `review_rating`).
  - Train/test split with heavy partitioning to scale (e.g., 800 partitions).
  - Train ALS:
    - `maxIter=10`, `regParam=0.01`, `rank=10`, `coldStartStrategy="drop"`.
  - Build helper mappings and recommendation functions:
    - `idx2user`, `idx2prod`, and broadcast dictionaries.
    - `recs_for_users(user_id_list, k=5)` to produce top‑k product recommendations with model scores.
  - **Evaluation**:
    - `RegressionEvaluator` to compute **RMSE** and **MAE** on predicted ratings.
      - RMSE around **6.4**, MAE around **5.0** (on a 1–5 rating scale, this indicates noisy predictions due to high variance and sparsity).
    - Precision@5 and recall@5 on held‑out users:
      - Very low **Precision@5 ≈ 0.000** and essentially zero recall.
      - Coverage is near **0%** of the item catalog for top‑5 lists in this configuration.

- **Association Rules (FP‑Growth)**:

  Two complementary uses are demonstrated:

  1. **Per‑user recommendation demo**
     - Build baskets of products per user (`collect_set(product_id)`).
     - Train `FPGrowth` with:
       - `minSupport` in the 0.01–0.005 range,
       - `minConfidence` in the 0.05–0.01 range.
     - Extract rules with **single‑item consequents** and interpret them as:
       > *If a user bought item A, recommend item B with confidence p.*
     - Generate user‑level top‑N recommendations based on rule confidence, excluding items already owned.
     - Achieve coverage around **32%** for sampled users (many users get at least one recommendation).

  2. **Quantitative evaluation**
     - Similar train/test split as ALS.
     - Use FP‑Growth rules to compute **Precision@5**, coverage, and a novelty proxy (average item popularity in recommended sets) over a large user sample.
     - On the full test sample, strict Precision@5 can be low (sparse, huge catalog), but coverage and interpretability are considerably better than ALS in this configuration.

- **Summary**:
  - **ALS**: Theoretically appealing but faces practical issues with extreme sparsity and a very long‑tail item catalog, leading to weak ranking metrics with default hyperparameters.
  - **FP‑Growth**: More interpretable, more efficient, and often gives usable recommendation lists for active users, despite some limitations in coverage and strict hit‑rate metrics.

- **Technologies**: PySpark MLlib (ALS, FPGrowth), Spark SQL, GCS.

---

### Technologies Used

- **Data & Storage**
  - **Amazon Reviews 2023** (McAuley‑Lab) on Hugging Face.
  - **Google Cloud Storage (GCS)** for raw, intermediate, and model artifact storage.
- **Processing & Modeling**
  - **PySpark / Spark SQL / Spark MLlib**
    - Distributed ETL, joins, feature engineering, ALS, FP‑Growth.
  - **Spark NLP**
    - Document assembly and **Universal Sentence Encoder** embeddings for review text.
  - **XGBoost for Spark**
    - Gradient‑boosted tree models on combined text embeddings + numeric features.
- **Languages & Tools**
  - **Python** (Jupyter notebooks).
  - GCP‑based Spark/YARN clusters for large‑scale execution.
  - Pandas and basic plotting libraries for EDA summaries on sampled data.

---

### Repository Structure

- `0. DownloadDataset2023.ipynb` – Download Amazon Reviews 2023 subsets and stage on GCS.
- `1. JoinDatasets_CellPhones.ipynb` – ETL pipeline to join reviews and metadata into one table.
- `2. EDA.ipynb` – Exploratory data analysis on the joined dataset.
- `3. ModelTraining.ipynb` – End‑to‑end ML pipeline for predicting review verification status.
- `4. Recommendation.ipynb` – ALS and FP‑Growth recommendation experiments and evaluation.

The notebooks together implement a complete big‑data workflow: **ingest → clean & join → explore → model → recommend** on tens of millions of Amazon cell phone reviews.

