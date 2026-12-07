# Online Retail: RFM Customer Segmentation, K-Means and Linear Regression

MSc Data Science with Extended Professional Practice

## Dataset
UCI Online Retail (Chen, 2015), https://archive.ics.uci.edu/dataset/352/online+retail
Place `Online Retail.xlsx` in this folder.

## Run
```bash
pip install -r requirements.txt
python customer_segmentation.py --data "Online Retail.xlsx"
```
Takes about 30 seconds. Outputs go to `outputs/`: figures (fig1-fig6), `customers_with_clusters.csv`, `results.json`, `report.pdf`.

## Method
1. Cleaning: remove duplicates, rows without CustomerID, cancellations (InvoiceNo starting with C) and non-positive quantity/price
2. Aggregate to one row per customer: Recency, Frequency, Monetary (RFM)
3. EDA: spend distribution, correlation of log-RFM variables
4. K-Means (K = 2..10) on log-transformed, standardised RFM; K chosen by silhouette score
5. Linear regression: log(1+Frequency) -> log(1+Monetary), 80:20 split, R2 / MAE / RMSE, residuals
