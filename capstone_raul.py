# CAPSTONE PROJECT
# Risk Management and Insurance

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_csv("data/capstone_finance.csv")

print(df.head())

print(df.info())

print(df.describe())


# INITIAL DATA QUALITY INSPECTION

# Check for duplicate records
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Check missing values in each column
print("\nMissing values:")
print(df.isnull().sum())

# Inspect industry names
print("\nIndustry categories:")
print(df["Industry"].value_counts(dropna=False))

# Inspect regions
print("\nRegion categories:")
print(df["Region"].value_counts(dropna=False))

# Inspect loan statuses
print("\nLoan statuses:")
print(df["Loan Status"].value_counts(dropna=False))

# Inspect loan amount formatting
print("\nLoan amount examples:")
print(df["Loan Amount"].head(15).to_list())

# Inspect profit formatting
print("\nProfit examples:")
print(df["Profit"].head(15).to_list())

# Check application dates that cannot be recognized as dates
dates = pd.to_datetime(df["Application Date"], errors="coerce")
print("\nInvalid or missing application dates:")
print(dates.isna().sum())

# Inspect employee counts
print("\nEmployee count statistics:")
print(df["Employees"].describe())

# Inspect interest rates
print("\nInterest rate statistics:")
print(df["Interest Rate"].describe())

# Investigate duplicate loan IDs
print("\nDuplicate loan IDs:")
print(df[df.duplicated(subset="Loan ID", keep=False)].sort_values("Loan ID"))

# Inspect invalid and missing application dates
invalid_dates = pd.to_datetime(df["Application Date"], errors="coerce").isna()
print("\nInvalid or missing date values:")
print(df.loc[invalid_dates, "Application Date"].value_counts(dropna=False))

# Inspect unusual employee counts
print("\nEmployee counts of 0 or unusually high values:")
print(df[df["Employees"] > 100]["Employees"].value_counts().sort_index())

# Inspect all unique industry spellings
print("\nIndustry names:")
for industry in sorted(df["Industry"].unique()):
    print(repr(industry))

# DATA QUALITY ISSUES IDENTIFIED:
# - 40 exact duplicate rows were found.
# - 30 application dates are missing.
# - Some application dates contain invalid or inconsistent formats.
# - 128 region values are missing.
# - 91 credit scores are missing.
# - Industry names contain spelling errors, inconsistent capitalization, and extra spaces.
# - Loan Amount and Profit are stored as text instead of numeric values.
# - Profit includes negative values representing business losses.
# - Employee counts include unusual values, including 9999.

# CLEAN

# Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicate rows
df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))
print("Remaining duplicate rows:", df.duplicated().sum())

# Convert application dates into datetime format
df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)

# Check how many dates are still missing or invalid
print("Missing or invalid dates:", df["application_date"].isna().sum())

# Standardize industry names
df["industry"] = df["industry"].str.strip().str.lower()

df["industry"] = df["industry"].replace({
    "resturants": "restaurants",
    "constrction": "construction"
})

# Check standardized industry categories
print("\nCleaned industry categories:")
print(df["industry"].value_counts())

# Convert loan amounts and profits from text to numbers
df["loan_amount"] = (
    df["loan_amount"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

df["profit"] = (
    df["profit"]
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

# Check the converted values
print("\nLoan amount data type:", df["loan_amount"].dtype)
print("Profit data type:", df["profit"].dtype)

print("\nLoan amount summary:")
print(df["loan_amount"].describe())

print("\nProfit summary:")
print(df["profit"].describe())

# Check missing values after cleaning
print("\nMissing values before handling:")
print(df.isnull().sum())

# Handle missing regions without deleting loan records
df["region"] = df["region"].fillna("Unknown")

# Keep missing dates and credit scores as missing
# These values will be excluded only from analyses that require them

print("\nMissing values after handling:")
print(df.isnull().sum())

# Investigate records with 9999 employees
print("\nRecords with 9999 employees:")
print(df[df["employees"] == 9999])

# The value 9999 appears to be an invalid placeholder rather than a realistic employee count, so these values were treated as missing.
df.loc[df["employees"] == 9999, "employees"] = pd.NA

print("Remaining 9999 employee values:",
      (df["employees"] == 9999).sum())

print("Missing employee values:", df["employees"].isna().sum())

# Final cleaning checks
print("\nFinal dataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate loan IDs:")
print(df["loan_id"].duplicated().sum())

print("\nFinal row count:", len(df))


# DERIVED COLUMNS

# Extract the application month from the application date
df["application_month"] = df["application_date"].dt.month_name()

# Create a flag identifying loans that defaulted
df["is_default"] = (df["loan_status"] == "Default").astype(int)

print("\nDerived columns:")
print(df[["application_date", "application_month",
          "loan_status", "is_default"]].head(10))


# DESCRIPTIVE SUMMARY

# Display summary statistics for the loan portfolio
print("\nDescriptive Summary:")
print(df[[
    "loan_amount",
    "interest_rate",
    "term_months",
    "credit_score",
    "employees",
    "profit"
]].describe())

# Calculate the number of loans in each status
print("\nLoan Status Summary:")
print(df["loan_status"].value_counts())

# Calculate the overall default rate
default_rate = df["is_default"].mean() * 100
print("\nOverall Default Rate:", round(default_rate, 2), "%")

# Calculate average profit
print("Average Profit:", round(df["profit"].mean(), 2))


# BUSINESS QUESTION 1

# Compare loan defaults across credit scores
credit_analysis = (
    df.dropna(subset=["credit_score"])
    .groupby("credit_score")
    .agg(
        total_loans=("loan_id", "count"),
        defaults=("is_default", "sum")
    )
)

# Calculate the default rate for each credit score
credit_analysis["default_rate"] = (
    credit_analysis["defaults"] / credit_analysis["total_loans"] * 100
)

# Display the results
print("\nCredit Score and Loan Default Analysis:")
print(credit_analysis)

# Group credit scores into ranges
credit_ranges = df.dropna(subset=["credit_score"]).copy()

credit_ranges["credit_range"] = pd.cut(
    credit_ranges["credit_score"],
    bins=[500, 550, 600, 650, 700, 750, 800, 851],
    labels=[
        "500-549",
        "550-599",
        "600-649",
        "650-699",
        "700-749",
        "750-799",
        "800-850"
    ],
    right=False
)

# Calculate loan defaults and default rates by credit range
credit_range_analysis = (
    credit_ranges.groupby("credit_range", observed=False)
    .agg(
        total_loans=("loan_id", "count"),
        defaults=("is_default", "sum")
    )
)

credit_range_analysis["default_rate"] = (
    credit_range_analysis["defaults"]
    / credit_range_analysis["total_loans"] * 100
)

print("\nDefault Rate by Credit Score Range:")
print(credit_range_analysis.round(2))

# Create a chart showing default rates by credit score range
plt.figure(figsize=(10, 6))

sns.barplot(
    x=credit_range_analysis.index,
    y=credit_range_analysis["default_rate"]
)

plt.title("Loan Default Rate by Credit Score Range")
plt.xlabel("Credit Score Range")
plt.ylabel("Default Rate (%)")

plt.tight_layout()
plt.savefig("charts/credit_default_rate.png")
plt.show()

# Finding: Borrowers with higher credit scores generally had lower default rates. The default rate was 27.82% for borrowers scoring 550-599, compared to only 0.92% for borrowers scoring 800-850.


# BUSINESS QUESTION 2

# Analyze profit by industry
industry_analysis = (
    df.groupby("industry")
    .agg(
        total_loans=("loan_id", "count"),
        total_profit=("profit", "sum"),
        average_profit=("profit", "mean")
    )
)

# Display the results
print("\nProfit Analysis by Industry:")
print(industry_analysis.sort_values("total_profit", ascending=False).round(2))

# Create a chart showing total profit by industry
plt.figure(figsize=(11, 6))

industry_chart = industry_analysis.sort_values("total_profit", ascending=False)

sns.barplot(
    x=industry_chart.index,
    y=industry_chart["total_profit"]
)

plt.title("Total Profit and Loss by Industry")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.xticks(rotation=35, ha="right")
plt.axhline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig("charts/industry_profit.png")
plt.show()

# Finding: Technology generated the highest total profit at $1,965,365.72, while restaurants had the largest loss at $4,605,903.11.


# BUSINESS QUESTION 3

# Inspect interest rate distribution
print("\nInterest Rate Summary:")
print(df["interest_rate"].describe())

print("\nNumber of Different Interest Rates:")
print(df["interest_rate"].nunique())


# Group loans by interest rate ranges
rate_analysis = df.copy()

rate_analysis["interest_range"] = pd.cut(
    rate_analysis["interest_rate"],
    bins=[6, 8, 10, 12, 14, 16, 18],
    labels=[
        "6%-8%",
        "8%-10%",
        "10%-12%",
        "12%-14%",
        "14%-16%",
        "16%-18%"
    ],
    right=False
)

# Calculate profit, defaults, and loan counts by interest range
rate_group_analysis = (
    rate_analysis.groupby("interest_range", observed=False)
    .agg(
        total_loans=("loan_id", "count"),
        total_profit=("profit", "sum"),
        average_profit=("profit", "mean"),
        defaults=("is_default", "sum")
    )
)

# Calculate default rate for each interest range
rate_group_analysis["default_rate"] = (
    rate_group_analysis["defaults"]
    / rate_group_analysis["total_loans"] * 100
)

print("\nProfit and Default Analysis by Interest Rate:")
print(rate_group_analysis.round(2))

# Create a chart showing average profit by interest rate
plt.figure(figsize=(10, 6))

sns.barplot(
    x=rate_group_analysis.index,
    y=rate_group_analysis["average_profit"]
)

plt.title("Average Profit per Loan by Interest Rate")
plt.xlabel("Interest Rate Range")
plt.ylabel("Average Profit ($)")
plt.axhline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig("charts/interest_rate_profit.png")
plt.show()

# Finding: Higher interest rates were associated with higher default rates and lower average profits. Loans with 6%-8% interest had an average profit of $2,159.71 and a 3.26% default rate, while loans with 14%-16% interest had an average loss of $6,726.56 and a 31.19% default rate.

# SAVE CLEAN DATA

df.to_csv("data/clean_data.csv", index=False)

print("\nCapstone complete. Clean data saved!")
