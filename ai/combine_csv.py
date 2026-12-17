import pandas as pd

# Read existing CSV
df = pd.read_csv("activity_duration.csv")

# Keep only registered employee records
df = df[df["Employee_ID"].str.startswith("EMP", na=False)]

# Combine duration employee-wise and activity-wise
combined = df.groupby(
    ["Employee_ID", "Activity"],
    as_index=False
).agg({
    "Start_Time": "min",
    "End_Time": "max",
    "Duration_Seconds": "sum",
    "Duration_Minutes": "sum"
})

# Save combined result
combined.to_csv("combined_duration.csv", index=False)

print("Combined Report:")
print(combined)

print("\nSaved as combined_duration.csv")