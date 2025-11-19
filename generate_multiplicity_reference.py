import numpy as np
import argparse
import matplotlib.pyplot as plt
import os

def load_mask_array(npz_path):
    """Load the mask array from the .npz file."""
    data = np.load(npz_path)
    if 'mask' in data:
        return data['mask']
    else:
        raise KeyError(f"'mask' key not found in {npz_path}. Found keys: {list(data.keys())}")

def compute_multiplicity_distribution(mask_array):
    """
    Compute the multiplicity distribution from a binary mask array.
    Returns:
        - unique multiplicities
        - normalized frequencies
    """
    multiplicities = mask_array.sum(axis=1).astype(int)
    unique, counts = np.unique(multiplicities, return_counts=True)
    probabilities = counts / counts.sum()
    return unique, probabilities, multiplicities

def plot_multiplicity_histogram(multiplicities, title, save_path):
    """Plot and save a histogram of multiplicities."""
    plt.figure()
    plt.hist(multiplicities, bins=np.arange(multiplicities.min(), multiplicities.max() + 2) - 0.5,
             alpha=0.85, color='slateblue', edgecolor='black')
    plt.title(title)
    plt.xlabel("Jet Multiplicity (# constituents)")
    plt.ylabel("Counts")
    plt.grid(True, linestyle='--', linewidth=0.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print(f"Saved multiplicity histogram to {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz_path', type=str, required=True,
                        help='Path to preprocessed jet .npz file (must contain "mask")')
    parser.add_argument('--output_path', type=str, required=True,
                        help='Path to output .npy file for multiplicity reference')
    parser.add_argument('--plot_path', type=str, default=None,
                        help='Optional path to save multiplicity histogram PNG')
    args = parser.parse_args()

    print(f"Loading mask from: {args.npz_path}")
    mask = load_mask_array(args.npz_path)

    print("Computing multiplicity distribution...")
    unique, probabilities, all_multiplicities = compute_multiplicity_distribution(mask)

    out_dict = {
        'multiplicities': unique,
        'probabilities': probabilities
    }

    np.save(args.output_path, out_dict)
    print(f"Saved multiplicity reference to {args.output_path}")

    # If no plot path is given, use a default path based on output_path
    if args.plot_path is None:
        args.plot_path = os.path.splitext(args.output_path)[0] + "_multiplicity_hist.png"

    print("Plotting multiplicity histogram...")
    plot_multiplicity_histogram(
        all_multiplicities,
        title="Jet Multiplicity Distribution",
        save_path=args.plot_path
    )

if __name__ == "__main__":
    main()
