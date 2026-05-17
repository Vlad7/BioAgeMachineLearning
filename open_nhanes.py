import pandas as pd

# Path to your downloaded NHANES .XPT file
file_path = 'adult.dat'


# Read the file into a DataFrame
#df = pd.read_sas(file_path, format='xport')

"""
import pandas as pd

# Define column widths based on the NHANES documentation/codebook
# Example widths (these change based on the specific survey year)
col_widths = [14, 1, 1, 3, 3, 3, 3] 
col_names = ['PublicID', 'Eligibility', 'MortStat', 'Cause_113', 'Infant_Cause', 'Age_At_Death', 'Year_of_Death']

# Read the .dat file
df = pd.read_fwf("mortality_file.dat", widths=col_widths, names=col_names)
print(df.head())
"""

colspecs = [(1,5), (20,20)]
names = ["SEQN", "AGE"]

#df = pd.read_fwf(file_path) #colspecs=colspecs, names=names)
df = pd.read_table(file_path, encoding="Latin-1") #colspecs=colspecs, names=names)
# Display the first few rows
#print(df.head())
print(df)