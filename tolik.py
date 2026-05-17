"""import cases as cs
import fill_empty as fe
import pandas as pd
import dataset_info as di
import matplotlib.pyplot as plt
import seaborn as sns
import sys


sys.stdout.reconfigure(encoding='utf-8', errors='ignore')
sys.stderr.reconfigure(encoding='utf-8', errors='ignore')

provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold = cs.case_4()  # 3   8

bones_female, method = fe.load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper,
                                             biomarkers_treshold=min_valid_biomarkers_treshold,
                                             imputing_method=di.ImputingMethod.mean)

provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold = cs.case_3()  # 3   8

bones_male, method = fe.load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper,
                                             biomarkers_treshold=min_valid_biomarkers_treshold,
                                             imputing_method=di.ImputingMethod.mean)

provider, version, type_, sex, age_lower, age_upper, is_hight_correlated_with_age, min_valid_biomarkers_treshold = cs.case_9()  # 3   8

biochemistry, method = fe.load_and_drop_dataset(provider, version, type_, sex, age_lower, age_upper,
                                             biomarkers_treshold=min_valid_biomarkers_treshold,
                                             imputing_method=di.ImputingMethod.mean)

bones = pd.concat([bones_male, bones_female], axis=0, ignore_index=True)

bone_age = bones.groupby("age").mean(numeric_only=True)
bio_age = biochemistry.groupby("age").mean(numeric_only=True)

merged = bone_age.merge(
    bio_age,
    left_index=True,
    right_index=True
)

corr = merged.corr(method="spearman")
plt.figure(figsize=(14, 12))
sns.set(font_scale=1.2)
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", cbar=True)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.show()
######################
pass
pass
pass"""
pass