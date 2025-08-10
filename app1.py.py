# Preprocess: Fill NA and Winsorize
X_input = X_input.apply(pd.to_numeric, errors='coerce')  # Critical fix
X_input.fillna(X_input.median(numeric_only=True), inplace=True)

# Only clip numeric columns
X_input = X_input.apply(
    lambda x: x.clip(lower=x.quantile(0.01), upper=x.quantile(0.99)) if x.dtype.kind in 'biufc' else x
)