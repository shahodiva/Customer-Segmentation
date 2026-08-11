import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="👥",
    layout="wide"
)


# ==========================================================
# CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

.main-title {
    font-size: 38px;
    font-weight: bold;
    text-align: center;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 17px;
    margin-bottom: 30px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# TITLE
# ==========================================================

st.markdown(
    '<div class="main-title">👥 Customer Segmentation Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Customer behavior analysis using K-Means clustering'
    '</div>',
    unsafe_allow_html=True
)


# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data():

    return pd.read_csv(
        "data/customer_segmented.csv"
    )


df = load_data()


# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("🎛️ Dashboard Controls")

st.sidebar.subheader("Segment Filter")

all_segments = sorted(
    df["Segment"].unique()
)

selected_segments = st.sidebar.multiselect(
    "Select customer segments",
    options=all_segments,
    default=all_segments
)


# Apply segment filter
filtered_df = df[
    df["Segment"].isin(selected_segments)
]


# ==========================================================
# CUSTOMER SEARCH
# ==========================================================

st.sidebar.subheader("🔎 Customer Search")

customer_id = st.sidebar.number_input(
    "Enter Customer ID",
    min_value=int(df["CustomerID"].min()),
    max_value=int(df["CustomerID"].max()),
    value=int(df["CustomerID"].min())
)


# ==========================================================
# KPI SECTION
# ==========================================================

st.subheader("📊 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "👥 Customers",
        f"{len(filtered_df):,}"
    )


with col2:

    avg_income = filtered_df["AnnualIncome"].mean()

    st.metric(
        "💰 Avg Income",
        f"₹{avg_income:,.0f}"
    )


with col3:

    avg_spending = filtered_df["SpendingScore"].mean()

    st.metric(
        "💳 Avg Spending Score",
        f"{avg_spending:.1f}"
    )


with col4:

    avg_purchase = filtered_df["TotalPurchaseAmount"].mean()

    st.metric(
        "🛒 Avg Purchase Value",
        f"₹{avg_purchase:,.0f}"
    )


# ==========================================================
# SEGMENT SUMMARY
# ==========================================================

st.subheader("📋 Customer Segment Summary")

segment_summary = filtered_df.groupby(
    "Segment"
).agg(

    CustomerCount=("CustomerID", "count"),

    AverageIncome=("AnnualIncome", "mean"),

    AverageSpendingScore=("SpendingScore", "mean"),

    AveragePurchaseFrequency=("PurchaseFrequency", "mean"),

    AverageOrderValue=("AvgOrderValue", "mean"),

    AverageTotalPurchase=("TotalPurchaseAmount", "mean"),

    AverageRecency=("Recency", "mean")

).round(2)


st.dataframe(
    segment_summary,
    use_container_width=True
)


# ==========================================================
# CHART 1 — SEGMENT DISTRIBUTION
# ==========================================================

st.subheader("📈 Customer Distribution by Segment")

fig1, ax1 = plt.subplots(
    figsize=(10, 5)
)

segment_counts = (
    filtered_df["Segment"]
    .value_counts()
)

sns.barplot(
    x=segment_counts.index,
    y=segment_counts.values,
    ax=ax1
)

ax1.set_xlabel("Customer Segment")
ax1.set_ylabel("Number of Customers")
ax1.set_title(
    "Number of Customers in Each Segment"
)

plt.xticks(rotation=20)

st.pyplot(fig1)

plt.close(fig1)


# ==========================================================
# CHART 2 — INCOME VS SPENDING
# ==========================================================

st.subheader("💰 Income vs Spending Score")

fig2, ax2 = plt.subplots(
    figsize=(10, 6)
)

sns.scatterplot(
    data=filtered_df,
    x="AnnualIncome",
    y="SpendingScore",
    hue="Segment",
    s=90,
    alpha=0.75,
    ax=ax2
)

ax2.set_title(
    "Annual Income vs Spending Score"
)

ax2.set_xlabel(
    "Annual Income"
)

ax2.set_ylabel(
    "Spending Score"
)

ax2.legend(
    title="Segment",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

st.pyplot(fig2)

plt.close(fig2)


# ==========================================================
# CHART 3 — PURCHASE FREQUENCY
# ==========================================================

st.subheader("🛒 Purchase Frequency vs Total Purchase")

fig3, ax3 = plt.subplots(
    figsize=(10, 6)
)

sns.scatterplot(
    data=filtered_df,
    x="PurchaseFrequency",
    y="TotalPurchaseAmount",
    hue="Segment",
    s=90,
    alpha=0.75,
    ax=ax3
)

ax3.set_title(
    "Purchase Frequency vs Total Purchase Amount"
)

ax3.set_xlabel(
    "Purchase Frequency"
)

ax3.set_ylabel(
    "Total Purchase Amount"
)

ax3.legend(
    title="Segment",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

st.pyplot(fig3)

plt.close(fig3)


# ==========================================================
# CHART 4 — SPENDING SCORE
# ==========================================================

st.subheader("💳 Spending Score by Segment")

spending_data = (
    filtered_df
    .groupby("Segment")["SpendingScore"]
    .mean()
    .sort_values(ascending=False)
)

fig4, ax4 = plt.subplots(
    figsize=(10, 5)
)

sns.barplot(
    x=spending_data.index,
    y=spending_data.values,
    ax=ax4
)

ax4.set_xlabel(
    "Customer Segment"
)

ax4.set_ylabel(
    "Average Spending Score"
)

ax4.set_title(
    "Average Spending Score by Segment"
)

plt.xticks(rotation=20)

st.pyplot(fig4)

plt.close(fig4)


# ==========================================================
# CHART 5 — RECENCY
# ==========================================================

st.subheader("⏱️ Customer Recency")

recency_data = (
    filtered_df
    .groupby("Segment")["Recency"]
    .mean()
    .sort_values(ascending=False)
)

fig5, ax5 = plt.subplots(
    figsize=(10, 5)
)

sns.barplot(
    x=recency_data.index,
    y=recency_data.values,
    ax=ax5
)

ax5.set_xlabel(
    "Customer Segment"
)

ax5.set_ylabel(
    "Average Recency (Days)"
)

ax5.set_title(
    "Average Recency by Segment"
)

plt.xticks(rotation=20)

st.pyplot(fig5)

plt.close(fig5)


# ==========================================================
# CUSTOMER DETAILS
# ==========================================================

st.subheader("👤 Customer Details")

customer_result = df[
    df["CustomerID"] == customer_id
]

if len(customer_result) > 0:

    st.dataframe(
        customer_result,
        use_container_width=True
    )

else:

    st.warning(
        "Customer ID not found."
    )


# ==========================================================
# DOWNLOAD DATA
# ==========================================================

st.subheader("⬇️ Download Segmented Customer Data")

csv_data = filtered_df.to_csv(
    index=False
).encode("utf-8")


st.download_button(
    label="Download Customer Data",
    data=csv_data,
    file_name="customer_segmented.csv",
    mime="text/csv"
)


# ==========================================================
# BUSINESS INSIGHTS
# ==========================================================

st.subheader("💡 Business Insights")

st.markdown("""
### 🟢 High-Value Customers
- Focus on loyalty programs.
- Provide premium products.
- Offer personalized recommendations.
- Encourage repeat purchases.

### 🔵 Budget Customers
- Provide affordable offers.
- Use discount campaigns.
- Introduce bundle products.
- Encourage higher purchase frequency.

### 🟠 At-Risk High-Value Customers
- Launch re-engagement campaigns.
- Provide personalized comeback offers.
- Send targeted recommendations.
- Monitor inactivity carefully.

### 🟣 High-Spending Customers
- Use cross-selling.
- Use upselling.
- Recommend complementary products.
- Reward repeat purchases.
""")


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.caption(
    "Customer Segmentation Project | "
    "Python • Pandas • Scikit-learn • Streamlit"
)