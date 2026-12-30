# Customer Segmentation Analysis using RFM and K-Means

## Project Overview
This project analyzes customer purchasing behavior using Recency, Frequency, and Monetary (RFM) analysis and K-Means clustering.

The objective is to identify customer groups and understand their purchasing patterns to support data-driven marketing and customer retention strategies.

## Dataset
A synthetic customer transaction dataset was generated using Python for practice and demonstration purposes.

It includes:
- Customer ID
- Invoice Number
- Invoice Date
- Quantity
- Unit Price
- Total Amount

## Tools and Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- K-Means Clustering

## Methodology
1. Generated customer transaction data.
2. Calculated Recency, Frequency, and Monetary values.
3. Applied logarithmic transformation and feature scaling.
4. Used the Elbow Method to examine the number of clusters.
5. Applied K-Means clustering with four clusters.
6. Evaluated clustering using the Silhouette Score.
7. Visualized customer segments and RFM distributions.

## Project Outputs
- Customer RFM analysis
- Customer cluster assignments
- Cluster summary
- Elbow Method visualization
- Customer segmentation scatter plot
- RFM distribution charts

## Business Applications
- Identify potentially high-value customers.
- Understand purchasing frequency and spending.
- Support targeted marketing campaigns.
- Identify customers who may need re-engagement.

## Important Note
The dataset is synthetic and was created for educational and internship project demonstration purposes. The results do not represent actual business customers.

## Author
Data Analytics Internship Project – Oasis Infobyte SIP

## Key Findings

- Cluster 0: Recently active customers with the highest average spending.
- Cluster 1: Largest customer segment, with strong purchasing frequency and spending.
- Cluster 2: Lowest-engagement customers, requiring re-engagement strategies.
- Cluster 3: Moderately valuable customers who may benefit from retention campaigns.

## Business Recommendations

- Provide loyalty rewards to recently active, high-value customers.
- Offer personalized promotions to regular customers.
- Run targeted re-engagement campaigns for inactive customers.
- Develop retention strategies based on customer purchasing behavior.