
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# --------------------------------
# 1. Project setup
# --------------------------------

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

np.random.seed(42)

# --------------------------------
# 2. Generate customer transactions
# --------------------------------

number_of_customers = 200
number_of_transactions = 1200

customer_ids = np.random.randint(
    1001, 1001 + number_of_customers,
    number_of_transactions
)

invoice_dates = pd.to_datetime(
    np.random.choice(
        pd.date_range("2025-01-01", "2025-12-31"),
        number_of_transactions
    )
)

data = pd.DataFrame({
    "InvoiceNo": range(50001, 50001 + number_of_transactions),
    "CustomerID": customer_ids,
    "InvoiceDate": invoice_dates,
    "Quantity": np.random.randint(1, 10, number_of_transactions),
    "UnitPrice": np.round(
        np.random.uniform(50, 2000, number_of_transactions), 2
    )
})

data["TotalAmount"] = data["Quantity"] * data["UnitPrice"]

data.to_csv("data/customer_transactions.csv", index=False)

print("Dataset created successfully!")
print(data.head())

# --------------------------------
# 3. Calculate RFM values
# --------------------------------

reference_date = data["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = data.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("TotalAmount", "sum")
).reset_index()

print("\nRFM Analysis:")
print(rfm.head())

rfm.to_csv("outputs/customer_rfm.csv", index=False)

# --------------------------------
# 4. Prepare data for clustering
# --------------------------------

features = rfm[["Recency", "Frequency", "Monetary"]].copy()

# Reduce skewness before scaling
features["Recency"] = np.log1p(features["Recency"])
features["Frequency"] = np.log1p(features["Frequency"])
features["Monetary"] = np.log1p(features["Monetary"])

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# --------------------------------
# 5. Find a suitable number of clusters
# --------------------------------

inertia_values = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    model.fit(scaled_features)
    inertia_values.append(model.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(range(2, 9), inertia_values, marker="o")
plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.savefig("outputs/elbow_method.png", bbox_inches="tight")
plt.close()

# --------------------------------
# 6. Apply K-Means clustering
# --------------------------------

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

rfm["Cluster"] = kmeans.fit_predict(scaled_features)

print("\nCluster distribution:")
print(rfm["Cluster"].value_counts().sort_index())

# --------------------------------
# 7. Analyze customer segments
# --------------------------------

cluster_summary = rfm.groupby("Cluster").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Recency=("Recency", "mean"),
    Average_Frequency=("Frequency", "mean"),
    Average_Monetary=("Monetary", "mean")
).round(2)

print("\nCustomer Segment Summary:")
print(cluster_summary)

cluster_summary.to_csv("outputs/cluster_summary.csv")

# --------------------------------
# 8. Visualize customer segments
# --------------------------------

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=rfm,
    x="Frequency",
    y="Monetary",
    hue="Cluster",
    palette="Set2",
    s=70
)

plt.title("Customer Segmentation using K-Means")
plt.xlabel("Purchase Frequency")
plt.ylabel("Total Spending")
plt.savefig("outputs/customer_segments.png", bbox_inches="tight")
plt.close()

# --------------------------------
# 9. Visualize RFM metrics
# --------------------------------

rfm[["Recency", "Frequency", "Monetary"]].hist(
    figsize=(10, 7),
    bins=20
)

plt.suptitle("Distribution of RFM Metrics")
plt.tight_layout()
plt.savefig("outputs/rfm_distribution.png", bbox_inches="tight")
plt.close()

# --------------------------------
# 10. Evaluate clustering
# --------------------------------

score = silhouette_score(scaled_features, rfm["Cluster"])

print("\nSilhouette Score:", round(score, 3))

rfm.to_csv("outputs/customer_segments.csv", index=False)

print("\n===================================")
print("CUSTOMER SEGMENTATION COMPLETED!")
print("Check the outputs folder.")
print("===================================")
