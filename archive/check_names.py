
import pandas as pd

file_path = 'filtered_DO_18GB.csv'

# Read first 1M rows
df = pd.read_csv(file_path, nrows=1000000, usecols=['CharacteristicName'])

print("Unique CharacteristicNames:")
counts = df['CharacteristicName'].value_counts()
for name, count in counts.items():
    print(f"'{name}': {count}")
