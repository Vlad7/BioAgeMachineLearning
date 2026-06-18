import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

complete_case_correlations = True
folder = "datasets"
#dataset_indexes = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
#dataset_indexes = [1, 2, 3, 4, 5, 6, 7]
#dataset_indexes = [5]
#dataset_indexes = [14] #Plasma Fasting Glucose
#dataset_indexes = [2,3,4,5,6,7,8,9,10,11,14,15,16,17,18,19]

dataset_indexes = [1,2,3,4,5,7,8,9,10,11,14,15,16,17,19]
#dataset_indexes = [20] #Selected for work
# Path to your downloaded NHANES .XPT file
databases = {0: "Demographic Variables and Sample Weights",
             1: "Albumin & Creatinine - Urine"}
file_path ={databases[0]:'DEMO_L.xpt',
            databases[1]: 'ALB_CR_L.xpt',
            "Cholesterol – High-Density Lipoprotein": 'HDL_L.xpt',
            "Cholesterol - Low-Density Lipoproteins (LDL) & Triglycerides":'TRIGLY_L.xpt',
            "Cholesterol - Total": 'TCHOL_L.xpt',
            "Fatty Acids - Washed RBCs": 'FAR_L.xpt',
            "Ferritin": 'FERTIN_L.xpt',
            "Folate - RBC" : 'FOLATE_L.xpt',
            "Folate Forms - Total & Individual – Washed RBCs": 'FFMR_L.xpt',
            "Glycohemoglobin" : 'GHB_L.xpt',
            "High-Sensitivity C-Reactive Protein": 'HSCRP_L.xpt',
            "Insulin" : 'INS_L.xpt',
            "Lead, Cadmium, Total Mercury, Selenium, & Manganese – Blood" : 'PBCD_L.xpt',
            "Mercury: Inorganic, Ethyl, and Methyl - Blood" : 'IHGEM_L.xpt',
            "Plasma Fasting Glucose" : "GLU_L.xpt",
            "Serum Folate Forms - Total & Individual - Serum" : 'FOLFMS_L.xpt',
            "Sex Steroid Hormone Panel - Serum" : 'TST_L.xpt',
            "Standard Biochemistry Profile": 'BIOPRO_L.xpt',
            "Transferrin Receptor" : 'TFR_L.xpt',
            "Vitamin D" : 'VID_L.xpt',                                                              #Max correl 0.442
            "Volatile Organic Compounds and Trihalomethanes/MTBE - Blood" : 'VOCWB_L.xpt'}          #Max correl 0.11

dataframes = {}

columns = {"Demographic Variables and Sample Weights": {'SEQN': 'id', 'RIDAGEYR': 'age', 'RIAGENDR': 'sex', 'RIDEXPRG': 'Pregnancy status at exam'},
            "Albumin & Creatinine - Urine": {'SEQN': 'id', 'URXUMA': 'Albumin, urine (ug/mL)', 'URXUMS': 'Albumin, urine (mg/L)', 'URXUCR': 'Creatinine, urine (mg/dL)', 'URXCRS':'Creatinine, urine (umol/L)'},
            "Cholesterol – High-Density Lipoprotein": {'SEQN': 'id', 'LBDHDD':'Direct HDL-Cholesterol (mg/dL)', 'LBDHDDSI' : 'Direct HDL-Cholesterol (mmol/L)'},
            "Cholesterol - Low-Density Lipoproteins (LDL) & Triglycerides": {'SEQN': 'id',
                                                                             'LBXTLG': 'Triglyceride (mg/dL)',
                                                                             'LBDTRSI': 'Triglyceride (mmol/L)',
                                                                             'LBDLDL':'LDL-Cholesterol, Friedewald (mg/dL)',
                                                                             'LBDLDLSI': 'LDL-Cholesterol, Friedewald (mmol/L)',
                                                                             'LBDLDLM': 'LDL-Cholesterol, Martin-Hopkins (mg/dL)',
                                                                             'LBDLDMSI': 'LDL-Cholesterol, Martin-Hopkins (mmol/L)',
                                                                             'LBDLDLN': 'LDL-Cholesterol, NIH equation 2 (mg/dL)',
                                                                             'LBDLDNSI': 'LDL-Cholesterol, NIH equation 2 (mmol/L)'},#!!!
            "Cholesterol - Total": {'SEQN': 'id', 'LBXTC':'Total Cholesterol (mg/dL)', 'LBDTCSI':'Total Cholesterol (mmol/L)'},  # Without WTPH2YR - Phlebotomy 2 Year Weight
            "Fatty Acids - Washed RBCs": {'SEQN': 'id', #All, but without WTPH2YR - Phlebotomy 2 Year Weight and codes for every
                                          'LBXPAN': 'alpha-Linolenic acid (C18:3n-3) (%)',
                                          'LBXP1A': 'Arachidic acid (C20:0) (%)',
                                          'LBXPRA': 'Arachidonic acid (C20:4n-6) (%)',
                                          'LBXPDA': 'Docosanoic acid (C22:0) (%)',
                                          'LBXPHA': 'Docosahexaenoic acid (C22:6n-3) (%)',
                                          'LBXPD3': 'Docosapentaenoic acid 3 (C22:5n-3) (%)',
                                          'LBXPD6': 'Docosapentaenoic acid (C22:5n-6) (%)',
                                          'LBXPTA': 'Docosatetraenoic acid (C22:4n-6) (%)',
                                          'LBXPED': '11,14-Eicosadienoic acid (C20:2n6) (%)',
                                          'LBXP1E': '11-Eicosenoic acid (C20:1n-9) (%)',
                                          'LBXPPE': 'Eicosapentaenoic acid (C20:5n-3) (%)',
                                          'LBXPLG': 'gamma-Linolenic acid (C18:3n-6) (%)',
                                          'LBXPGH': 'homo-gamma-Linolenic acid(C20:3n-6) (%)',
                                          'LBXP1G': 'Tetracosanoic acid (C24:0) (%)',
                                          'LBXPNL': 'Linoleic acid (C18:2n-6) (%)',
                                          'LBXPMR': 'Myristic acid (C14:0) (%)',
                                          'LBXPNR': '15-Tetracosenoic acid (C24:1n9) (%)',
                                          'LBXPOL': 'Oleic acid (C18:1n-9) (%)',
                                          'LBXPPL': 'Palmitoleic acid (16:1n-7) (%)',
                                          'LBXPPM': 'Palmitic acid (C16:0) (%)',
                                          'LBXPST': 'Stearic acid (C18:0) (%)'},
            "Ferritin": {'SEQN': 'id', 'LBXFER' : 'Ferritin(ng/mL)', 'LBDFERSI': 'Ferritin(µg/L)'}, # without WTPH2YR - Phlebotomy 2 Year Weight
            "Folate - RBC" : {'SEQN': 'id', 'LBDRFO' : 'RBC folate (ng/mL)', 'LBDRFOSI':'RBC folate (nmol/L)'},
            "Folate Forms - Total & Individual – Washed RBCs": {'SEQN': 'id',  #All, but without WTPH2YR - Phlebotomy 2 Year Weight and codes for every
                                                                'LBDRF7SI': 'Total Folate, RBC (nmol/L)',
                                                                'LBXRF1SI': '5-Methyl-tetrahydrofolate, RBC (nmol/L)',
                                                                'LBXRF2SI': 'Folic acid, RBC (nmol/L)',
                                                                'LBXRF3SI': '5-Formyl-tetrahydrofolate, RBC (nmol/L)',
                                                                'LBXRF4SI': 'Tetrahydrofolate, RBC (nmol/L)',
                                                                'LBXRF5SI': '5,10-Methenyl-tetrahydrofolate (nmol/L)',
                                                                'LBXRF6SI': 'MeFox oxidation product, RBC (nmol/L)'},
            "Glycohemoglobin" : {'SEQN': 'id',
                                 'LBXGH': 'Glycohemoglobin (%)'},# without WTPH2YR - Phlebotomy 2 Year Weight
            "High-Sensitivity C-Reactive Protein": {'SEQN': 'id',
                                                    'LBXHSCRP' :'HS C-Reactive Protein (mg/L)'},
            "Insulin" : {'SEQN': 'id',
                         'LBXIN': 'Insulin (uU/mL)',
                         'LBDINSI': 'Insulin (pmol/L)'},
            "Lead, Cadmium, Total Mercury, Selenium, & Manganese – Blood" : {},
            "Mercury: Inorganic, Ethyl, and Methyl - Blood" : {},
            "Plasma Fasting Glucose" : {'SEQN': 'id',
                                        'LBXGLU': 'Fasting Glucose (mg/dL)',
                                        'LBDGLUSI': 'Fasting Glucose (mmol/L)'},
            "Serum Folate Forms - Total & Individual - Serum" : {'SEQN': 'id',
                                                                 'LBDFOTSI': 'Serum total folate (nmol/L)',
                                                                 'LBDFOT': 'Serum total folate (ng/mL)',
                                                                 'LBXSF1SI': '5-Methyl-tetrahydrofolate (nmol/L)',
                                                                 'LBXSF2SI': 'Folic acid (nmol/L)',
                                                                 'LBXSF3SI': '5-Formyl-tetrahydrofolate (nmol/L)',
                                                                 'LBXSF4SI': 'Tetrahydrofolate (nmol/L)',
                                                                 'LBXSF5SI': '5,10-Methenyl-tetrahydrofolate (nmol/L)',
                                                                 'LBXSF6SI': 'Mefox oxidation product (nmol/L)'},
            "Sex Steroid Hormone Panel - Serum" : {'SEQN': 'id',
                                                   'LBX17H': '17α-hydroxyprogesterone (ng/dL)',
                                                   'LBD17HSI': '17α-hydroxyprogesterone (nmol/L)',
                                                   'LBXAND': 'Androstenedione (ng/dL)',
                                                   'LBDANDSI': 'Androstenedione (nmol/L)',
                                                   'LBXAMH': 'Anti-Mullerian hormone (ng/mL)',
                                                   'LBDAMHSI': 'Anti-Mullerian hormone (pmol/L)',
                                                   'LBXDHE': 'DHEAS (µg/dL)',
                                                   'LBDDHESI': 'DHEAS (µmol/L)',
                                                   'LBXEST': 'Estradiol (pg/mL)',
                                                   'LBDESTSI': 'Estradiol (pmol/L)',
                                                   'LBXESO': 'Estrone (ng/dL)',
                                                   'LBDESOSI': 'Estrone (pmol/L)',
                                                   'LBXES1': 'Estrone Sulfate (pg/mL)',
                                                   'LBDES1SI': 'Estrone Sulfate (pmol/',
                                                   'LBXFSH': 'Follicle Stimulating Hormone (mIU/mL)',
                                                   'LBXLUH': 'Luteinizing Hormone (mIU/mL)',
                                                   'LBXPG4': 'Progesterone (ng/dL)',
                                                   'LBDPG4SI': 'Progesterone (nmol/L)',
                                                   'LBXSHBG': 'SHBG (nmol/L)',
                                                   'LBXTST': 'Testosterone, total (ng/dL)',
                                                   'LBDTSTSI': 'Testosterone, total (nmol/L)'},
            "Standard Biochemistry Profile": {'SEQN': 'id',
                                              'LBXSATSI': 'Alanine Aminotransferase (ALT) (IU/L)',
                                              'LBXSAL': 'Albumin, refrigerated serum (g/dL)',
                                              'LBDSALSI': 'Albumin, refrigerated serum (g/L)',
                                              'LBXSAPSI': 'Alkaline Phosphatase (ALP) (IU/L)',
                                              'LBXSASSI': 'Aspartate Aminotransferase (AST) (IU/L)',
                                              'LBXSC3SI': 'Bicarbonate (mmol/L)',
                                              'LBXSBU': 'Blood Urea Nitrogen (mg/dL)',
                                              'LBXSCLSI': 'Chloride (mmol/L)',
                                              'LBXSCK': 'Creatine Phosphokinase (CPK) (U/L)',
                                              'LBXSCR': 'Creatinine, refrigerated serum (mg/dL)',
                                              'LBDSCRSI': 'Creatinine, refrigerated serum (umol/L)',
                                              'LBXSGB': 'Globulin (g/dL)',
                                              'LBDSGBSI': 'Globulin (g/L)',
                                              'LBXSGL': 'Glucose, refrigerated serum (mg/dL)',
                                              'LBDSGLSI': 'Glucose, refrigerated serum (mmol/L)',
                                              'LBXSGTSI': 'Gamma Glutamyl Transferase (GGT) (IU/L)',
                                              'LBXSIR': 'Iron, refrigerated serum (µg/dL)',
                                              'LBDSIRSI': 'Iron, refrigerated serum (umol/L)',
                                              'LBXSLDSI': 'Lactate Dehydrogenase (LDH) (U/L)',
                                              'LBXMAGN': 'Magnesium (mg/dL)',
                                              'LBXSOSSI': 'Osmolality (mmol/Kg)',
                                              'LBXSPH': 'Phosphorus (mg/dL)',
                                              'LBDSPHSI': 'Phosphorus (mmol/L)',
                                              'LBXSKSI': 'Potassium (mmol/L)',
                                              'LBXSNASI': 'Sodium (mmol/L)',
                                              'LBXSTB': 'Total Bilirubin (mg/dL)',
                                              'LBDSTBSI': 'Total Bilirubin (umol/L)',
                                              'LBXSCA': 'Total Calcium (mg/dL)',
                                              'LBDSCASI': 'Total Calcium (mmol/L)',
                                              'LBXSCH': 'Cholesterol, refrigerated serum (mg/dL)',
                                              'LBDSCHSI': 'Cholesterol, refrigerated serum (mmol/L)',
                                              'LBXSTP': 'Total Protein (g/dL)',
                                              'LBDSTPSI': 'Total Protein (g/L)',
                                              'LBXSTR': 'Triglycerides, refrig serum (mg/dL)',
                                              'LBDSTRSI': 'Triglycerides, refrig serum (mmol/L)',
                                              'LBXSUA': 'Uric acid (mg/dL)',
                                              'LBDSUASI': 'Uric acid (umol/L)'},
            "Transferrin Receptor" : {'SEQN': 'id',
                                      'LBXTFR': 'Transferrin receptor (mg/L)',
                                      'LBDTFRSI': 'Transferrin receptor (nmol/L)'},
            "Vitamin D" : {'SEQN': 'id',
                           'LBXVIDMS': '25OHD2+25OHD3 (nmol/L)',
                           'LBXVD2MS': '25OHD2 (nmol/L)',
                           'LBXVD3MS': '25OHD3 (nmol/L)',
                           'LBXVE3MS': 'epi-25OHD3 (nmol/L)'},
            "Volatile Organic Compounds and Trihalomethanes/MTBE - Blood": {'SEQN': 'id',
                                                                            'LBX2DF': 'Blood 2,5-Dimethylfuran (ng/mL)',
                                                                            'LBXV06': 'Blood Hexane (ng/mL)',
                                                                            'LBXV07N': 'Blood Heptane (ng/mL)',
                                                                            'LBXV08N': 'Blood Octane (ng/mL)',
                                                                            'LBXV1D': 'Blood 1,2-Dichlorobenzene (ng/mL)',
                                                                            'LBXV2A': 'Blood 1,2-Dichloroethane (ng/mL)}',
                                                                            'LBXV3B': 'Blood 1,3-Dichlorobenzene (ng/mL)',
                                                                            'LBXV4C': 'Blood Tetrachloroethene (ng/mL)',
                                                                            'LBXVAPN': 'Blood a-pinene (ng/mL)',
                                                                            'LBXVBF': 'Blood Bromoform (ng/mL)',
                                                                            'LBXVBM': 'Blood Bromodichloromethane (ng/mL)',
                                                                            'LBXVBZ': 'Blood Benzene (ng/mL)',
                                                                            'LBXVBZN': 'Blood Benzonitrile (ng/mL)',
                                                                            'LBXVC6': 'Blood Cyclohexane (ng/mL)',
                                                                            'LBXVCB': 'Blood Chlorobenzene (ng/mL)',
                                                                            'LBXVCF': 'Blood Chloroform (ng/mL)',
                                                                            'LBXVCM': 'Blood Dibromochloromethane (ng/mL)',
                                                                            'LBXVCT': 'Blood Carbon Tetrachloride (ng/mL)',
                                                                            'LBXVDB': 'Blood 1,4-Dichlorobenzene (ng/mL)',
                                                                            'LBXVDEE': 'Blood Diethyl Ether (ng/mL)',
                                                                            'LBXVEA': 'Blood Ethyl Acetate (ng/mL)',
                                                                            'LBXVEB': 'Blood Ethylbenzene (ng/mL)',
                                                                            'LBXVEC': 'Blood Chloroethane (ng/mL)',
                                                                            'LBXVFN': 'Blood Furan (ng/mL)',
                                                                            'LBXVIBN': 'Blood Isobutyronitrile (ng/mL)',
                                                                            'LBXVIPB': 'Blood Isopropylbenzene (ng/mL)',
                                                                            'LBXVMC': 'Blood Methylene Chloride (ng/mL)',
                                                                            'LBXVMCP': 'Blood Methylcyclopentane (ng/mL)',
                                                                            'LBXVME': 'Blood MTBE (ng/mL)',
                                                                            'LBXVMIK': 'Blood Methyl Isobutyl Ketone (ng/mL)',
                                                                            'LBXVOX': 'Blood o-Xylene (ng/mL)',
                                                                            'LBXVST': 'Blood Styrene (ng/mL)',
                                                                            'LBXVTC': 'Blood Trichloroethene (ng/mL)',
                                                                            'LBXVTE': 'Blood 1,1,1-Trichloroethane (ng/mL)',
                                                                            'LBXVTHF': 'Blood Tetrahydrofuran (ng/mL)',
                                                                            'LBXVTO': 'Blood Toluene (ng/mL)',
                                                                            'LBXVTP': 'Blood 1,2,3-Trichloropropane (ng/mL)',
                                                                            'LBXVXY': 'Blood m-/p-Xylene (ng/mL)'}}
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

#colspecs = [(1,5), (20,20)]
#names = ["SEQN", "AGE"]

#df = pd.read_fwf(file_path) #colspecs=colspecs, names=names)
#df = pd.read_table(file_path, encoding="Latin-1") #colspecs=colspecs, names=names)
import pandas as pd

for dataset_key in file_path.keys():
    dataframes[dataset_key] = pd.read_sas(folder+"/"+file_path[dataset_key], format="xport")

keys = list(dataframes.keys())
print(keys)
print(dataframes["Demographic Variables and Sample Weights"]["RIDAGEYR"])


dataframes_projection_columns = {}
for dataset_name in columns.keys():
    old_attr = []
    new_attr = []
    for attr in columns[dataset_name].keys():
        old_attr.append(attr)

    filtered = dataframes[dataset_name][old_attr]
    filtered.replace([7777, 8888, 9999], pd.NA, inplace=True)               #NHANES often uses codes like: 7777 = Refused, 8888 = Don’t know, 9999 = Missing
    dataframes_projection_columns[dataset_name] = filtered.rename(
        columns=columns[dataset_name])

demographic = dataframes_projection_columns["Demographic Variables and Sample Weights"]
#is_present = "80" in demographic["age"]
# Extract 'age' and find raw integer indices where it contains '80'
#mask = demographic.apply(lambda x: "80" in x.get("age", ""))
#raw_indices = demographic[mask].index.tolist()

#age_more_eighteenth = demographic["age"]=="80."
#print("Demographics")
#print(demographic["age"])

mask = demographic["age"].astype(str).str.contains("80.0.", na=False)

raw_indices = demographic[mask].index.tolist()

print("Demographics")

with pd.option_context('display.max_rows', None, 'display.max_columns', None):
    print(demographic.loc[raw_indices, "age"])
# Returns a new DataFrame with renamed columns






df_merged=dataframes_projection_columns[keys[0]]
#for i in range(1, len(keys)):
for i in dataset_indexes:

    # Identify columns in the new dataframe that aren't in df_merged yet
    #cols_to_use = dataframes[keys[i]].columns.difference(df_merged.columns).tolist()

    # Ensure the merge key is included for the join
    #cols_to_use.append("SEQN")

    # Merge using only the unique columns
    #df_merged = df_merged.merge(dataframes[keys[i]][cols_to_use], on="SEQN", how="inner") # inner: use intersection of keys from both frames,
    df_merged = df_merged.merge(dataframes_projection_columns[keys[i]], on="id", how="inner") # inner: use intersection of keys from both frames,

#df_demographic = pd.read_sas(folder+"/"+file_path["Demographic Variables and Sample Weights"], format="xport")
#df_alb_creat = pd.read_sas(folder+"/"+file_path["Albumin & Creatinine - Urine"], format="xport")

print(df_merged)

#df_merged = df_demographic.merge(df_alb_creat, on="SEQN", how="inner") #inner: use intersection of keys from both frames,
                                                                       # similar to a SQL inner join; preserve the order
                                                                       # of the left keys.
"""onHashable or a sequence of the previous
Column or index level names to join on. These must be found in both DataFrames. 
If on is None and not merging on indexes then this defaults to the intersection of the columns in both DataFrames."""



print(df_merged.head())
# Display the first few rows
#print(df.head())
print(df_merged)

#1. Yes, positive lab pregnancy test or self-reported pregnant at exam
#3	Cannot ascertain if the participant is pregnant at exam
df_merged_not_pregnancy = df_merged[df_merged['Pregnancy status at exam'] != 1]
df_merged_not_pregnancy = df_merged_not_pregnancy.drop(columns=['Pregnancy status at exam'])
male_df = df_merged_not_pregnancy[df_merged_not_pregnancy['sex'] == 1]
female_df = df_merged_not_pregnancy[df_merged_not_pregnancy['sex'] == 2]
male_df = male_df.drop(columns=['sex'])
male_df = male_df.drop(columns=['id'])
female_df = female_df.drop(columns=['sex'])
female_df = female_df.drop(columns=['id'])
# Martin-Hopkins
# Remove where triglicerides more than 400
male_df = male_df[male_df["Triglyceride (mg/dL)"] <= 400]
female_df = female_df[female_df["Triglyceride (mg/dL)"] <= 400]

def find_correlations(df, is_complete_case=True):
    age_col="age"
    X = df.copy()

    if age_col not in X.columns:
        raise ValueError("Age column missing")

    age = X[age_col].values
    biomarkers = X.drop(columns=[age_col])


    if is_complete_case:

        isnan_biomarkers = np.isnan(biomarkers.values)
        any_is_nan = isnan_biomarkers.any(axis=1)

        mask = ~any_is_nan
        X_clean = biomarkers[mask]  # Masked biomarkers dataframe
        age_clean = age[mask]  # Masked age dataframe
        #input_dataframe_with_age = X[mask]  # Masked input dataframe with age
        print("SIZE: {0}".format(len(age_clean)))
    else:
        X_clean = biomarkers  # Biomarkers dataframe
        age_clean = age  # Age dataframe
        #input_dataframe_with_age = X  # Input dataframe with age

    corrs_pearson = {}
    p_values_pearson = {}
    t_values_pearson = {}

    corrs_spearman = {}
    p_values_spearman = {}
    t_values_spearman = {}

    for i in range(X_clean.shape[1]):
        # if self.method == "spearman":
        r_s, p_value_spearman = spearmanr(X_clean.iloc[:, i], age_clean)
        # else:
        r_p, p_value_pearson = pearsonr(X_clean.iloc[:, i], age_clean)
        # corrs_pearson.append(abs(correlation_coefficient)

        corrs_pearson[X_clean.columns[i]] = r_p
        corrs_spearman[X_clean.columns[i]] = r_s

        p_values_pearson[X_clean.columns[i]] = p_value_pearson
        p_values_spearman[X_clean.columns[i]] = p_value_spearman

        n = len(X_clean.iloc[:, i])
        df = n - 2
        t_value_pearson = r_p * np.sqrt(df / (1 - r_p ** 2))
        t_value_spearman = r_s * np.sqrt(df / (1 - r_s ** 2))

        t_values_pearson[X_clean.columns[i]] = t_value_pearson
        t_values_spearman[X_clean.columns[i]] = t_value_spearman

    method = "spearman"

    corr_with_age_abs = {}
    if method == "spearman":
        corr_with_age = corrs_spearman

    else:
        corr_with_age = corrs_pearson

    for key in corr_with_age.keys():
        corr_with_age_abs[key] = np.abs(corr_with_age[key])


    # Сортуємо за зв'язком з віком
    features_sorted = sorted(corr_with_age_abs.keys(), key=lambda x: corr_with_age_abs[x], reverse=True)


    print("\nAll correlations with age: \n")
    for feature in features_sorted:
        print("{0}: {1}".format(feature, corr_with_age[feature]))

        """
        if self.is_remove_multicolinearity:
            print("\n\nAfter multicolinearity removing correlations with age: \n")
            for feature in selected:
                print("{0}: {1}".format(feature, corr_with_age[feature]))
    
        print("\nSelected corrs_{0}: \n".format(self.method) + str(self.selected_features_))
    
        for x in self.selected_features_:
            print("{0}: {1}".format(x, corr_with_age[x]))
        """

print("\nMale\n")
print(male_df)
#find_correlations(male_df, complete_case_correlations)

print("\nFemale\n")
print(female_df)
#find_correlations(female_df, complete_case_correlations)

# Write to multiple sheets
with pd.ExcelWriter('NHANES_2021_2023_SELECTED.xlsx') as writer:
    male_df.to_excel(writer, sheet_name='Male', index=False)
    female_df.to_excel(writer, sheet_name='Female', index=False)