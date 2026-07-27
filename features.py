"""Module with features tags"""

from enum import Enum

#############################################################################
##################### GERONTOLOGY DATASET BIOMARKERS ########################
#############################################################################

# Gerontology biochemistry both versions (old and new) common features
gerontology_biochemistry_both_versions=['AlT',
                           'Cholesterol',
                           'Cholesterol-HDL',
                           'Cholesterol-LDL',
                           'Cholesterol-VLDL',
                           'Creatinine',
                           'Glucose in plasma after 2 hours SGTT',
                           'Glucose in plasma basal',
                           'Triglycerides',
                           'Urea'
]

# Gerontology biochemistry old version additionally features (old version of dataset =
# = common features + old additionally
gerontology_biochemistry_old_additionally=['Atherogenic index']

# Gerontology biochemistry new version additionally features (new version of dataset =
# = common features + new additionally
gerontology_biochemistry_new_additionally=['Alkaline phosphatase',
                           'AsT',
                           'HOMA index',
                           'Insuline basal',
]

# Gerontology bones all features (newest version)
gerontology_bones_all=['BMI',
                    'FRAX-all',
                    'FRAX-hip',
                    'Lumbar spine BMD',    #'LS BMD'
                    'Right femoral neck BMD', #'RFN BMD'
                    'Left femoral neck BMD', #'LFN BMD'
                    'BMD of right proximal part of the femor', #'BMD of RPPF'
                    'BMD of left proximal part of the femor', #'BMD of LPPF'
                    'Radius 33% BMD', #'R 33% BMD'
                    'TBS'
]

# Gerontology bones all features (newest version) ukrainian language
gerontology_bones_all_ukrainian=['ІМТ',
                    'FRAX-всі',
                    'FRAX-стегно',
                    'Поперековий відділ хребта МЩКТ',    #'LS BMD'
                    'Шийка правої стегнової кістки МЩКТ', #'RFN BMD'
                    'Шийка лівої стегнової кістки МЩКТ', #'LFN BMD'
                    'Проксимальний відділ правої стегнової кістки МЩКТ', #'BMD of RPPF'
                    'Проксимальний відділ лівої стегнової кістки МЩКТ', #'BMD of LPPF'
                    'Променева кістка 33% МЩКТ', #'R 33% BMD'
                    'TBS'
]

print('Data was imported')

gerontology_bones_hight_correlation_with_age = ["Frax-all", "FRAX-hip"]

# Gerontology gematology all features

gerontology_gematology_all=[
    'ESR',
    'MCH',
    'MCHC',
    'MCV',
    'MPV',
    'PDW',
    'RDW',
    'Granulocytes',
    'Hematocrit',
    'Hemoglobin',
    'Leukocytes',
    'Lymphocytes',
    'Monocyte',
    'Red blood cells',
    'Thrombocrit',
    'Thrombocytes',
    ]

# Gerontology gematology that hight correlates with age
# Pisaruk version, that correlates most with age near 0.15
# from biological age book

gerontology_gematology_hight_correlation_with_age = ['RDW',
    'Hematocrit',
    'Hemoglobin',
    'Thrombocytes',
    'ESR']

########################################################################################################
####################################### NHANES DATASET FEATURES ########################################
########################################################################################################

# NHANES NHANES3_HDTrain all features
NHANES_NHANES3_HDTrain_all = [
    'sampleID',
    'year',
    'wave',
    'gender',
    'age',
    'annual_income',
    'income_recode',
    'education',
    'edu',
    'ethnicity',
    'race',
    'poverty_ratio',
    'pregnant',
    'adl',
    'bmi',
    'height',
    'waist',
    'weight',
    'btotpf',
    'ffm',
    'fm',
    'fev',
    'fev_1000',
    'grip_r',
    'grip_l',
    'grip_d',
    'grip_scaled',
    'health',
    'lnwalk',
    'vomeas',
    'albumin',
    'albumin_gL',
    'alp',
    'lnalp',
    'bun',
    'lnbun',
    'creat',
    'creat_umol',
    'lncreat',
    'lncreat_umol',
    'glucose',
    'glucose_mmol',
    'ttbl',
    'uap',
    'lnuap',
    'bap',
    'basopa',
    'eosnpa',
    'lymph',
    'mcv',
    'monopa',
    'neut',
    'rbc',
    'rdw',
    'wbc',
    'cadmium',
    'crp',
    'crp_cat',
    'lncrp',
    'cyst',
    'dbp',
    'sbp',
    'meanbp',
    'pulse',
    'ggt',
    'glucose_fasting',
    'insulin',
    'phpfast',
    'hba1c',
    'lnhba1c',
    'hdl',
    'ldl',
    'trig',
    'totchol',
    'vitaminA',
    'vitaminE',
    'vitaminB12',
    'vitaminC',
    'eligstat',
    'status',
    'ucod_leading',
    'diabetes',
    'hyperten',
    'permth_int',
    'time',
    'kdm0',
    'kdm_advance0',
    'phenoage0',
    'phenoage_advance0'
]

# NHANES NHANES3_HDTrain biochemistry all
NHANES_NHANES3_HDTrain_biochemistry_all=[
    'albumin',
    'albumin_gL',
    'alp',
    'bun',
    'creat',
    'creat_umol',
    'glucose',
    'glucose_mmol',
    'ttbl',
    'glucose_fasting',
    'insulin',
    'phpfast',
    'hdl',
    'ldl',
    'trig',
    'totchol'
]

# NHANES NHANES3_HDTrain biochemistry selected as in gerontology biochemistry new version
NHANES_NHANES3_HDTrain_biochemistry_selected=[
    'alp',
    'creat_umol',
    'glucose_mmol',
    'phpfast',
    'hdl',
    'ldl',
    'trig',
    'totchol'
]

# NHANES NHANES3_HDTrain biochemistry selected as in gerontology biochemistry new version
NHANES_NHANES2021_2023_laboratory_selected_inner=[
    'Glycohemoglobin (%)',  # !!!!!!!!!!!!!!!!!! Female Male Bio
    'Fasting Glucose (mmol/L)',                      #!!!!!!!!!!!!!!!!!! Female Male Bio
    'Total Folate, RBC (nmol/L)',
    'HS C-Reactive Protein (mg/L)',
    'DHEAS (µg/dL)',  # !!!!!!!!!!!!Female Male Bio
    'Follicle Stimulating Hormone (mIU/mL)',  # !!!!!!!!!!!! Female Male Bio
    'Albumin, refrigerated serum (g/L)',
    'Blood Urea Nitrogen (mg/dL)',
    'Luteinizing Hormone (mIU/mL)',
    'Creatinine, refrigerated serum (umol/L)',
    'Phosphorus (mmol/L)',
    'Androstenedione (ng/dL)',
    'Osmolality (mmol/Kg)',
    'Progesterone (nmol/L)',
    'Testosterone, total (nmol/L)',
    'Triglycerides, refrig serum (mmol/L)',
    'Lactate Dehydrogenase (LDH) (U/L)',
    '11,14-Eicosadienoic acid (C20:2n6) (%)',
    'Direct HDL-Cholesterol (mmol/L)',
    'Estradiol (pg/mL)',
    'LDL-Cholesterol, Martin-Hopkins (mmol/L)',
    'Insulin (uU/mL)',
    'Aspartate Aminotransferase (AST) (IU/L)',
    'Alanine Aminotransferase (ALT) (IU/L)',
    'Bicarbonate (mmol/L)',
    'Estrone Sulfate (pg/mL)',
    'Total Cholesterol (mmol/L)',
    'Magnesium (mg/dL)'
    #'Cholesterol, refrigerated serum (mmol/L)'
    #'Albumin, urine (mg/L)',
    #'Creatinine, urine (umol/L)',
    #'Triglyceride (mmol/L)',
]

# NHANES NHANES3_HDTrain biochemistry selected as in gerontology biochemistry new version
NHANES_NHANES2021_2023_laboratory_selected=[
    'Anti-Mullerian hormone (pmol/L)',
    'Follicle Stimulating Hormone (mIU/mL)',  # !!!!!!!!!!!! Female Male Bio
    'Estradiol (pg/mL)',
    'DHEAS (µg/dL)',  # !!!!!!!!!!!!Female Male Bio
    'Androstenedione (ng/dL)',
    'Luteinizing Hormone (mIU/mL)',
    'Estrone Sulfate (pg/mL)',
    'Progesterone (nmol/L)',
    'Estrone (pmol/L)',
    'Blood Urea Nitrogen (mg/dL)',
    '17α-hydroxyprogesterone (nmol/L)',
    'Glycohemoglobin (%)',  # !!!!!!!!!!!!!!!!!! Female Male Bio
    '25OHD2+25OHD3 (nmol/L)',
    'Osmolality (mmol/Kg)',
    'epi-25OHD3 (nmol/L)',
    '25OHD3 (nmol/L)',
    'Lactate Dehydrogenase (LDH) (U/L)',
    'Fasting Glucose (mmol/L)',                      #!!!!!!!!!!!!!!!!!! Female Male Bio
    '11,14-Eicosadienoic acid (C20:2n6) (%)',
    'Bicarbonate (mmol/L)',
    'Alkaline Phosphatase (ALP) (IU/L)',
    'Testosterone, total (nmol/L)',
    'Aspartate Aminotransferase (AST) (IU/L)',
    'Triglycerides, refrig serum (mmol/L)',
    'Sodium (mmol/L)',
    'Gamma Glutamyl Transferase (GGT) (IU/L)',
    'Globulin (g/L)',
    'Direct HDL-Cholesterol (mmol/L)',
    'Total Cholesterol (mmol/L)',
    'Albumin, refrigerated serum (g/L)',
    'SHBG (nmol/L)',
    'Creatine Phosphokinase (CPK) (U/L)',
    'Insulin (uU/mL)',
    'LDL-Cholesterol, NIH equation 2 (mmol/L)'


    #'Total Folate, RBC (nmol/L)',
    #'HS C-Reactive Protein (mg/L)',
    #'Creatinine, refrigerated serum (umol/L)',
    #'Phosphorus (mmol/L)',
    #'LDL-Cholesterol, Martin-Hopkins (mmol/L)',
    #'Insulin (uU/mL)',
    #'Alanine Aminotransferase (ALT) (IU/L)',
    #'Magnesium (mg/dL)'
    #'Cholesterol, refrigerated serum (mmol/L)'
    #'Albumin, urine (mg/L)',
    #'Creatinine, urine (umol/L)',
    #'Triglyceride (mmol/L)',
]

NHANES_NHANES2021_2023_laboratory_selected_ukrainian=[
    'Антимюллерів гормон (пмоль/л)',
    'Фолікулостимулюючий гормон (мОд/мл)',
    'Естрадіол (пг/мл)',
    'ДГЕА-С (мкг/дл)',  # !!!!!!!!!!!!Female Male Bio
    'Андростендіон (нг/дл)',
    'Лютеїнізуючий гормон (мОд/мл)',
    'Сульфат естрону (пг/мл)',
    'Прогестерон (нмоль/л)',
    'Естрон (пмоль/л)',
    'Азот сечовини крові (мг/дл)',
    '17α-гідроксипрогестерон (нмоль/л)',
    'Глікогемоглобін (%)',  # !!!!!!!!!!!!!!!!!! Female Male Bio
    '5OHD2+25OHD3 (нмоль/л)',
    'Осмоляльність (ммоль/кг)',
    'епі-25OHD3 (нмоль/л)',
    '25OHD3 (нмоль/л)',
    'Лактатдегідрогеназа (ЛДГ) (Од/л))',
    'Глюкоза натщесерце (ммоль/л)',                      #!!!!!!!!!!!!!!!!!! Female Male Bio
    '11,14-Ейкосадієнова кислота (C20:2n6) (%)',
    'Бікарбонат (ммоль/л)',
    'Лужна фосфатаза (ЛФ) (Од/л)',
    'Тестостерон, загальний (нмоль/л)',
    'Аспартатамінотрансфераза (АСТ) (Од/л)',
    'Тригліцериди, охолоджена сироватка (ммоль/л)',
    'Натрій (ммоль/л)',
    'Гамма-глутамілтрансфераза (ГГТ) (Од/л)',
    'Глобулін (г/л)',
    'Прямий ЛПВЩ-холестерин (ммоль/л)',
    'Загальний холестерин (ммоль/л)',
    'Альбумін, охолоджена сироватка (г/л)',
    'ГЗСГ (нмоль/л)',
    'Креатинфосфокіназа (КФК) (од/л)',
    'Інсулін (мкОд/мл)',
    'ЛПНЩ-холестерин, рівняння NIH 2 (ммоль/л)'

    #'Фолати в еритроцитах (нмоль/л)',
    #'Високочутливий С-реактивний білок (мг/л)',

      # !!!!!!!!!!!! Female Male Bio



    #'Креатинін, охолоджена сироватка (мкмоль/л)',
    #'Фосфор (ммоль/л)',









    #'ЛПНЩ-холестерин, Мартін-Хопкінс (ммоль/л)',


    #'Аланін-амінотрансфераза (АЛТ) (Од/л)',



    #'Магній (мг/дл)'


]
NHANES_NHANES2021_2023_laboratory_selected_inner_ukrainian=[
    'Глікогемоглобін (%)',  # !!!!!!!!!!!!!!!!!! Female Male Bio
    'Глюкоза натщесерце (ммоль/л)',                      #!!!!!!!!!!!!!!!!!! Female Male Bio
    'Фолати в еритроцитах (нмоль/л)',
    'Високочутливий С-реактивний білок (мг/л)',
    'ДГЕА-С (мкг/дл)',  # !!!!!!!!!!!!Female Male Bio
    'Фолікулостимулюючий гормон (мОд/мл)',  # !!!!!!!!!!!! Female Male Bio
    'Альбумін, охолоджена сироватка (г/л)',
    'Азот сечовини крові (мг/дл)',
    'Лютеїнізуючий гормон (мОд/мл)',
    'Креатинін, охолоджена сироватка (мкмоль/л)',
    'Фосфор (ммоль/л)',
    'Андростендіон (нг/дл)',
    'Осмоляльність (ммоль/кг)',
    'Прогестерон (нмоль/л)',
    'Тестостерон, загальний (нмоль/л)',
    'Тригліцериди, охолоджена сироватка (ммоль/л)',
    'Лактатдегідрогеназа (ЛДГ) (Од/л))',
    '11,14-Ейкосадієнова кислота (C20:2n6) (%)',
    'Прямий ЛПВЩ-холестерин (ммоль/л)',
    'Естрадіол (пг/мл)',
    'ЛПНЩ-холестерин, Мартін-Хопкінс (ммоль/л)',
    'Інсулін (мкОд/мл)',
    'Аспартатамінотрансфераза (АСТ) (Од/л)',
    'Аланін-амінотрансфераза (АЛТ) (Од/л)',
    'Бікарбонат (ммоль/л)',
    'Сульфат естрону (пг/мл)',
    'Загальний холестерин (ммоль/л)',
    'Магній (мг/дл)'


]

# NHANES NHANES3_HDTrain antropometry biomarkers
NHANES_NHANES3_HDTrain_antropometry=[
    'bmi',
    'height',
    'waist',
    'weight',
]


# !!! Create comment
features_NHANES3_HDTrain_gematology=[
    'lymph',
    'mcv',
    'monopa',
    'rbc',
    'rdw',
    'wbc',
]

"""
class Feature(Enum):
    MCH = 1
    MCHC = 2
    MCV = 3
    MPV = 4
    PDW = 5
    RDW = 6
    Hematocrit = 7
    Hemoglobin = 8
    Granulocytes = 9
    Red_blood_cells = 10
    Leukocytes = 11
    Lymphocytes = 12
    Monocyte = 13
    Thrombocrit = 14
    Thrombocytes = 15
    ESR = 16
"""

#features1 = [for e in Feature]


#!!! Додати ознаки антропометрії бази даних інституту геронтології і біомаркери крові NHANES
