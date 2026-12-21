import numpy as np

def min_max_scale(x):
    x = np.asarray(x, dtype = float)
    x_min = np.min(x,axis = 0)
    x_max = np.max(x, axis = 0)
    denom = x_max - x_min
    safe_denom = np.where(denom==0,1,denom)
    return (x - x_min)/safe_denom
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