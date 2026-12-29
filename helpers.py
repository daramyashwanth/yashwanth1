import numpy as np

def min_max_scale(x):
    x = np.asarray(x, dtype = float)
    x_min = np.min(x,axis = 0)
    x_max = np.max(x, axis = 0)
    denom = x_max - x_min
    safe_denom = np.where(denom==0,1,denom)
    return (x - x_min)/safe_denom

def train_test_split(x,y,test_size=0.2 , seed=42):
    x = np.asarray(x)
    y = np.asarray(y)
    if len(x) != len(y):
        raise ValueError("x and y must have same number of rows")
    n = len(x)
    test_len = int(n*test_size)

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)


    test_idx = indices[:test_len]
    train_idx = indices[test_len:]
    x_train = x[train_idx]
    x_test = x[test_idx]
    y_train = y[train_idx]
    y_test = y[test_idx]
    return x_train,x_test,y_train,y_test

if __name__ == "__main__":
    # Test 1: Normal 2D table (3 samples, 2 features)
    data = [
    [10, 100],
    [20, 200],
    [30, 300]
    ]
    print("Test 1:\n", min_max_scale(data))

    # Test 2: Edge case (column 1 is constant)
    const_data = [
    [10, 5],
    [20, 5],
    [30, 5]
    ]
    print("Test 2:\n", min_max_scale(const_data))

    # Test 3: Check split sizes and X/y alignment
    X_sample = [[1], [2], [3], [4], [5]]
    y_sample = [10, 20, 30, 40, 50]
    X_tr, X_te, y_tr, y_te = train_test_split(X_sample, y_sample, test_size=0.4, seed=42)
    print("X_train:", X_tr.flatten(), "| y_train:", y_tr)
    print("X_test:", X_te.flatten(), "| y_test:", y_te)

    # Test 4: Dataset with more than 5 rows (catches hardcoded sizes)
    X_six = [[1], [2], [3], [4], [5], [6]]
    y_six = [10, 20, 30, 40, 50, 60]
    X_tr6, X_te6, y_tr6, y_te6 = train_test_split(X_six, y_six, test_size=0.5, seed=42)
    print("Test 4 train:", X_tr6.flatten(), "| y:", y_tr6)
    print("Test 4 test:", X_te6.flatten(), "| y:", y_te6)
