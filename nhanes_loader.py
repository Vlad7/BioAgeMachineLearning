import pandas as pd

# Load the XPT file into a DataFrame
df = pd.read_sas('DEMO_L.xpt')

print(df.head())