import pandas as pd

demo_df = pd.DataFrame({'Categorical Feature': ['socks', 'fox', 'socks', 'box']})

dummies = pd.get_dummies(demo_df)

# real data
print('{}\n'.format(demo_df))

# one hot encoded
print(dummies)
