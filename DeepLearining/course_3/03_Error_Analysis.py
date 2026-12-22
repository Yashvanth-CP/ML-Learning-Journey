"""Course 3, Week 2 (part 1): error analysis and mismatched data. Errors are fractions."""

# 1. Error analysis: ceiling for each cause of mistakes
def error_analysis(cause_counts, n_checked, dev_error):
    for cause, count in cause_counts.items():
        share = count / n_checked              # share of checked mistakes
        ceiling = dev_error * share            # most the error can drop
        print(f"  {cause:12} {share:5.0%} of mistakes -> error drops at most {ceiling:.1%}")

# 2. Incorrect labels: is it worth fixing them?
def mislabeled_analysis(dev_error, n_checked, n_mislabeled):
    due_to_labels = dev_error * n_mislabeled / n_checked
    other = dev_error - due_to_labels
    print(f"  overall dev error          : {dev_error:.1%}")
    print(f"  errors due to wrong labels : {due_to_labels:.1%}")
    print(f"  errors due to other causes : {other:.1%}")
    return "Worth fixing labels" if due_to_labels > other else "Fix other causes first"

# 3. Mismatched data: use a train-dev set (same distribution as train, not trained on)
def mismatch_report(human, train, train_dev, dev, test=None):
    print(f"  avoidable bias  (train - human)    : {train - human:.1%}")
    print(f"  variance        (train-dev - train): {train_dev - train:.1%}")
    print(f"  data mismatch   (dev - train-dev)  : {dev - train_dev:.1%}")
    if test is not None:
        print(f"  overfit to dev  (test - dev)       : {test - dev:.1%}")
    gaps = {"avoidable bias": train - human,
            "variance": train_dev - train,
            "data mismatch": dev - train_dev}
    biggest = max(gaps, key=gaps.get)
    print(f"  biggest problem: {biggest}")
    return biggest

if __name__ == "__main__":
    print("1. Error analysis (dev error 10%, 100 mistakes checked)")
    error_analysis({"dog": 8, "big cat": 43, "blurry": 61}, 100, 0.10)

    print("2. Incorrect labels (dev error 10%, 100 checked, 6 mislabeled)")
    print("  ->", mislabeled_analysis(0.10, 100, 6))

    print("3. Data mismatch (human 0%, train 1%, train-dev 1.5%, dev 10%, test 10.5%)")
    mismatch_report(0.0, 0.01, 0.015, 0.10, 0.105)