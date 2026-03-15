import pandas as pd

df = pd.read_csv("model_cq3_shifted.csv")

# rewrite id column sequentially
df["id"] = range(1, len(df) + 1)

df.to_csv("model_cq3_shifted.csv", index=False)