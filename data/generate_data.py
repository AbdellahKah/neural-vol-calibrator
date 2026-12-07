import os
import argparse
import numpy as np
from data.surfaces import generate_dataset

def main():
    parser = argparse.ArgumentParser(description="Generate IV surface dataset")
    parser.add_argument("--model", default="heston", choices=["heston", "sabr"], help="Model type to generate data for")
    parser.add_argument("--n-surfaces", type=int, default=50_000, help="Number of surfaces to generate")
    args = parser.parse_args()

    print(f"Starting dataset generation for {args.model.upper()}...")
    # Generating 50,000 surfaces might take hours.
    # For a quicker test, you can change n_surfaces to 500 or 1000.
    X, y = generate_dataset(
        n_surfaces=args.n_surfaces,
        model_type=args.model,
        n_paths=100_000,
        base_seed=42,
        verbose=True
    )

    save_dir = f"data/saved/{args.model}"
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "X.npy"), X)
    np.save(os.path.join(save_dir, "y.npy"), y)
    print(f"Dataset saved to {save_dir}/")

if __name__ == "__main__":
    main()
