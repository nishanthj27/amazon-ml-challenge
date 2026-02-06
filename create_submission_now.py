# save as create_submission_now.py
import numpy as np
import pandas as pd

print("Creating submission from available predictions...")

# Load test data
test_df = pd.read_csv('dataset/test.csv')

# Load the best available predictions (improved version)
predictions_log = np.load('outputs/oof_preds/mpnet_lgb_test_log.npy')

# Convert from log scale to actual prices
prices = np.expm1(predictions_log)
prices = np.clip(prices, 0.01, 5000)  # Ensure reasonable price range

# Create submission dataframe
submission = pd.DataFrame({
    'sample_id': test_df['sample_id'],
    'price': prices
})

# Save to the required location
submission.to_csv('dataset/test_out.csv', index=False)

print("✅ Submission created successfully!")
print(f"Total predictions: {len(submission)}")
print(f"Price statistics:")
print(f"  Mean: ${prices.mean():.2f}")
print(f"  Median: ${np.median(prices):.2f}")
print(f"  Min: ${prices.min():.2f}")
print(f"  Max: ${prices.max():.2f}")

# Show sample of submission
print("\nFirst 10 predictions:")
print(submission.head(10))

# Final check
print(f"\n✅ READY TO SUBMIT: dataset/test_out.csv")
print(f"File has {len(submission)} rows with columns: {submission.columns.tolist()}")
