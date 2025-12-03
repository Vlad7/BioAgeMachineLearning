import enum as e

class Result(e.Enum):
    train_data = 1
    test_data = 2
    train_ages = 3
    test_ages = 4
    train_data_scaled = 5
    test_data_scaled = 6
    centers = 7
    u = 8
    clusters_biological_age = 9
    r2 = 10
    mae = 11
    mse = 12
    correlation = 13
    predicts = 14
