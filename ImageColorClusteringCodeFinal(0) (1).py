import os
import glob
import time
import math
from typing import Dict, List, Tuple, Any
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import statistics
import random

# CONFIGURATION


DATASET_ROOT = "/Users/jerrour/Downloads/dataset/dataset"

PREDEFINED_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Deep Black": (0, 0, 0),
    "Forest Green": (34, 139, 34),
    "Rich Brown": (165, 82, 42),
    "Soft Pink": (255, 182, 193),
    "Sand Beige": (245, 222, 179),
    "Warm Orange": (255, 165, 0),
    "Vibrant Red": (255, 0, 0),
    "Pure White": (255, 255, 255),
    "Sky Blue": (135, 206, 235),
    "Bright Yellow": (255, 255, 51),
    "Electric Purple": (191, 64, 191),
}

DATASET_SIZES = {
    "1": {"name": "Small (500 images)", "folder": "small", "max_images": 500},
    "2": {"name": "Medium (1500 images)", "folder": "medium", "max_images": 1500},
    "3": {"name": "Large (3000 images)", "folder": "large", "max_images": 3000},
    "4": {"name": "Quick Test (80 images)", "folder": "quick", "max_images": 80},
}

EXPERIMENT_RESULTS: Dict[str, Dict[str, Dict[str, list]]] = {}


# UTILITIES


def list_images(folder_path: str) -> List[str]:
    image_paths: List[str] = []
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
    image_paths.sort()
    return image_paths


def get_image_paths_for_size(size_info: Dict[str, str]) -> List[str]:
    folder_name = size_info["folder"]
    max_images = size_info["max_images"]

    folder_path = os.path.join(DATASET_ROOT, folder_name)
    if not os.path.isdir(folder_path):
        raise RuntimeError(f"Dataset folder not found: {folder_path}")

    all_images = list_images(folder_path)
    if not all_images:
        raise RuntimeError(f"No images found inside: {folder_path}")

    selected = all_images[:max_images]

    print("\n[1] LOADING IMAGES...")
    print(f" Dataset folder : {folder_path}")
    print(f" Found          : {len(all_images)} images total")
    print(f" Selected       : {len(selected)} images for analysis\n")

    return selected


def load_image_as_array(path: str, max_size: int = 256) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_size, max_size))
    return np.array(img, dtype=np.float32)


# COLOR HELPERS


def average_color(img_array: np.ndarray) -> np.ndarray:
    return img_array.mean(axis=(0, 1))


def closest_predefined_color(rgb: np.ndarray) -> Tuple[str, float]:
    r, g, b = rgb
    best_name = None
    best_dist = float("inf")

    for name, (cr, cg, cb) in PREDEFINED_COLORS.items():
        dr = r - cr
        dg = g - cg
        db = b - cb
        dist = math.sqrt(dr * dr + dg * dg + db * db)
        if dist < best_dist:
            best_dist = dist
            best_name = name

    return best_name, best_dist


# MERGE SORT


def merge(left, right):
    merged = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i][1]["count"] >= right[j][1]["count"]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def merge_sort_color_stats(items):
    if len(items) <= 1:
        return items

    mid = len(items) // 2
    left = merge_sort_color_stats(items[:mid])
    right = merge_sort_color_stats(items[mid:])
    return merge(left, right)


# INSERTION SORT


def insertion_sort_color_stats(items):
    arr = items[:]
    for i in range(1, len(arr)):
        key_item = arr[i]
        j = i - 1
        while j >= 0 and arr[j][1]["count"] < key_item[1]["count"]:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key_item
    return arr


# K-MEANS


def init_centroids(points: np.ndarray, k: int) -> np.ndarray:
    if len(points) < k:
        raise ValueError("Number of points must be >= k")
    indices = np.random.choice(len(points), k, replace=False)
    return points[indices].astype(np.float64)


def assign_points(points: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    labels = np.zeros(len(points), dtype=np.int32)
    for i, p in enumerate(points):
        best_idx = 0
        best_dist = float("inf")
        for c_idx, c in enumerate(centroids):
            dr = p[0] - c[0]
            dg = p[1] - c[1]
            db = p[2] - c[2]
            dist = dr * dr + dg * dg + db * db
            if dist < best_dist:
                best_dist = dist
                best_idx = c_idx
        labels[i] = best_idx
    return labels


def update_centroids(points: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    dim = points.shape[1]
    new_centroids = np.zeros((k, dim), dtype=np.float64)
    counts = np.zeros(k, dtype=np.int32)

    for idx, label in enumerate(labels):
        new_centroids[label] += points[idx]
        counts[label] += 1

    for c_idx in range(k):
        if counts[c_idx] > 0:
            new_centroids[c_idx] /= counts[c_idx]
        else:
            rand_idx = np.random.randint(0, len(points))
            new_centroids[c_idx] = points[rand_idx]

    return new_centroids


def kmeans_clustering(points: np.ndarray, k: int = 3, max_iters: int = 20, tol: float = 1e-4):
    centroids = init_centroids(points, k)

    for _ in range(max_iters):
        labels = assign_points(points, centroids)
        new_centroids = update_centroids(points, labels, k)

        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break

    return centroids, labels


def analyze_with_kmeans(image_paths):
    stats = {name: {"count": 0, "distances": []} for name in PREDEFINED_COLORS}
    stats["Uncategorized"] = {"count": 0, "distances": []}

    print("[2] COLOR CATEGORIZATION (K-MEANS / DOMINANT COLOR)\n")

    for idx, path in enumerate(image_paths, start=1):
        try:
            img_array = load_image_as_array(path)
            pixels = img_array.reshape(-1, 3)

            max_pixels = 1000
            if len(pixels) > max_pixels:
                indices = np.random.choice(len(pixels), max_pixels, replace=False)
                pixels_sample = pixels[indices]
            else:
                pixels_sample = pixels

            centroids, labels = kmeans_clustering(pixels_sample, k=3, max_iters=20)
            counts = np.bincount(labels, minlength=3)
            dominant_idx = int(np.argmax(counts))
            dominant = centroids[dominant_idx]

            color_name, dist = closest_predefined_color(dominant)
            if dist > 100:
                stats["Uncategorized"]["count"] += 1
                stats["Uncategorized"]["distances"].append(dist)
            else:
                stats[color_name]["count"] += 1
                stats[color_name]["distances"].append(dist)

        except Exception as e:
            print(f"Error reading {path}: {e}")

        if idx % 50 == 0:
            print(f" Processed {idx}/{len(image_paths)} images...")

    return stats


# ANALYSIS (MERGE SORT)


def analyze_with_merge_sort(image_paths):
    stats = {name: {"count": 0, "distances": []} for name in PREDEFINED_COLORS}
    stats["Uncategorized"] = {"count": 0, "distances": []}

    print("[2] COLOR CATEGORIZATION (MERGE SORT / AVERAGE COLOR)\n")

    for idx, path in enumerate(image_paths, start=1):
        try:
            img_array = load_image_as_array(path)
            avg_rgb = average_color(img_array)
            color_name, dist = closest_predefined_color(avg_rgb)

            if dist > 100:
                stats["Uncategorized"]["count"] += 1
                stats["Uncategorized"]["distances"].append(dist)
            else:
                stats[color_name]["count"] += 1
                stats[color_name]["distances"].append(dist)

        except Exception as e:
            print(f" Error reading {path}: {e}")

        if idx % 50 == 0:
            print(f" Processed {idx}/{len(image_paths)} images...")

    return stats


# PRINT RESULTS


def print_color_results(stats, total_images, title, sort_algo="merge"):
    print("\n[3] COLOR ANALYSIS RESULTS -", title)
    print("=======================================\n")

    items = [
        (name, data)
        for name, data in stats.items()
        if data["count"] > 0 and name != "Uncategorized"
    ]

    if sort_algo == "insertion":
        sorted_items = insertion_sort_color_stats(items)
    else:
        sorted_items = merge_sort_color_stats(items)

    for idx, (name, data) in enumerate(sorted_items, start=1):
        count = data["count"]
        percentage = (count / total_images) * 100
        r, g, b = PREDEFINED_COLORS[name]
        hex_color = "#%02x%02x%02x" % (r, g, b)
        avg_dist = sum(data["distances"]) / len(data["distances"])

        print(f"{idx}. {name}")
        print(f" Images      : {count} ({percentage:.1f}%)")
        print(f" Target color: {hex_color}")
        print(f" Avg distance: {avg_dist:.1f}\n")

    if stats["Uncategorized"]["count"] > 0:
        print(" UNCATEGORIZED IMAGES:")
        count = stats["Uncategorized"]["count"]
        percentage = (count / total_images) * 100
        avg_dist = sum(stats["Uncategorized"]["distances"]) / len(
            stats["Uncategorized"]["distances"]
        )
        print(f" Count: {count} ({percentage:.1f}%)")
        print(f" Avg distance: {avg_dist:.1f}")


# THEORETICAL ESTIMATE


def theoretical_estimate(algorithm_name: str, N: int) -> str:
    if N <= 0:
        return "N/A"

    time_per_op = 0.01

    if "Merge Sort" in algorithm_name:
        ops = N * math.log2(N)
        theoretical_time_us = ops * time_per_op
        complexity = "O(N log N)"
    elif "Insertion Sort" in algorithm_name:
        ops = N ** 2
        theoretical_time_us = ops * time_per_op
        complexity = "O(N^2)"
    else:
        return "N/A"

    return f"{theoretical_time_us:.2f} µs ({complexity})"


def theoretical_estimate_value(algorithm_name: str, N: int) -> float:
    if N <= 0:
        return 0.0

    C = 0.01
    if "Merge Sort" in algorithm_name:
        return C * N * math.log2(N)
    elif "Insertion Sort" in algorithm_name:
        return C * (N ** 2)
    return 0.0


# EXPERIMENT TABLES (SMALL + LARGE INPUTS)


def measure_execution_time(
        func,
        data,
        runs: int = 20,
        warmup: int = 3,
        inner_reps: int = 4
) -> List[float]:


    times: List[float] = []

    total_random_runs = warmup + runs
    for i in range(total_random_runs):

        seq = data[:]
        random.shuffle(seq)

        inner_times: List[float] = []
        for j in range(inner_reps):
            start = time.perf_counter()
            func(seq)
            elapsed_us = (time.perf_counter() - start) * 1_000_000

            if j > 0:
                inner_times.append(elapsed_us)


        avg_inner = statistics.mean(inner_times)

        if i >= warmup:
            times.append(avg_inner)

    return times


# =========================================================================
def generate_table(algorithm_name, func, input_sizes):
    group = "Small" if max(input_sizes) <= 30 else "Large"

    if algorithm_name not in EXPERIMENT_RESULTS:
        EXPERIMENT_RESULTS[algorithm_name] = {
            "Small": {'N': [], 'Best': [], 'Avg': [], 'Worst': []},
            "Large": {'N': [], 'Best': [], 'Avg': [], 'Worst': []}
        }

    current_results = EXPERIMENT_RESULTS[algorithm_name][group]

    print(f"\n===== {algorithm_name} — EXECUTION ANALYSIS ({group} Inputs) =====\n")
    print("-" * 80)


    for size in input_sizes:
        print(f"\n[ Input Size N = {size} ]")
        print("-" * 50)


        dummy = list(range(size))

        times = measure_execution_time(func, dummy, runs=20, warmup=3, inner_reps=4)

        # -------------------------------------------------------------



        times_sorted = sorted(times)
        best_time = times_sorted[0]


        idx_90 = int(0.9 * len(times_sorted)) - 1
        worst_time = times_sorted[idx_90]


        experimental_average = statistics.mean(times)

        theoretical_value = theoretical_estimate_value(algorithm_name, size)


        current_results["N"].append(size)
        current_results["Best"].append(best_time)
        current_results["Avg"].append(experimental_average)
        current_results["Worst"].append(worst_time)

        # -------------------------------------------------------------

        col_width = 16
        header_width = 16
        total_width = header_width + col_width + 1

        separator = "-" * total_width

        header_row = "{:<{}} | {:>{}}".format("Experiment", header_width, "Time (µs)", col_width - 2)

        print(separator)
        print(header_row)
        print(separator)

        for i in range(20):
            row = "{:<{}} | {:>{}.3f}".format(f"Time {i + 1}", header_width, times[i], col_width - 2)
            print(row)

        print(separator)

        # -------------------------------------------------------------

        print(f"Best Case:           {best_time:.3f} µs")
        print(f"Average Case:        {experimental_average:.3f} µs")
        print(f"Worst Case:          {worst_time:.3f} µs")
        print(f"Experimental Average: {experimental_average:.3f} µs")
        print(f"Theoretical Estimate: {theoretical_value:.3f} µs")

        if theoretical_value > 0:
            exp_theory_ratio = experimental_average / theoretical_value
            print(f"Experimental/Theory Ratio: {exp_theory_ratio:.3f}")

        print("\n" + "=" * 50 + "\n")



# =========================================================================



def fake_merge_sort_process(data):
    items = [(i, {"count": i % 5}) for i in data]
    merge_sort_color_stats(items)


def fake_insertion_sort_process(data):
    items = [(i, {"count": i % 5}) for i in data]
    insertion_sort_color_stats(items)


def run_experiments():
    small_inputs = [15, 20, 25, 30]
    large_inputs = [90, 95, 100, 105]

    print("\n================ SMALL INPUTS (SORTING) ================\n")
    generate_table("Merge Sort", fake_merge_sort_process, small_inputs)
    generate_table("Insertion Sort", fake_insertion_sort_process, small_inputs)

    print("\n================ LARGE INPUTS (SORTING) ================\n")
    generate_table("Merge Sort", fake_merge_sort_process, large_inputs)
    generate_table("Insertion Sort", fake_insertion_sort_process, large_inputs)


# VISUAL CHARTS


def plot_time_comparison(merge_ms, insertion_ms):
    labels = ["Merge Sort", "Insertion Sort"]
    times = [merge_ms, insertion_ms]

    plt.figure(figsize=(7, 5))
    bars = plt.bar(labels, times)
    plt.ylabel("Execution time (ms)")
    plt.title("Sorting Algorithms Comparison ")

    for bar, t in zip(bars, times):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{t:.4f} ms",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()
    plt.show()


def plot_difference_chart(merge_ms, insertion_ms):
    difference = abs(merge_ms - insertion_ms)

    labels = ["Merge Sort", "Insertion Sort"]
    times = [merge_ms, insertion_ms]

    plt.figure(figsize=(7, 5))
    bars = plt.bar(labels, times)

    plt.ylabel("Execution time (ms)")
    plt.title("Difference Between Merge Sort and Insertion Sort ")

    for bar, t in zip(bars, times):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{t:.4f} ms",
            ha="center",
            va="bottom"
        )

    plt.text(
        0.5, max(times) * 0.9,
        f"Difference: {difference:.4f} ms",
        ha="center",
        fontsize=12,
        color="red"
    )

    plt.tight_layout()
    plt.show()


# ADDED FUNCTION


def plot_exp_vs_theory_original():
    if not EXPERIMENT_RESULTS:
        return



    algorithms = ["Merge Sort", "Insertion Sort"]
    sizes = ["Small", "Large"]

    for algo in algorithms:
        for size in sizes:

            data = EXPERIMENT_RESULTS[algo][size]

            if not data["N"]:
                continue

            N_values = data["N"]
            avg_vals = np.array(data["Avg"], dtype=float)

            theory_vals = np.array([theoretical_estimate_value(algo, N) for N in N_values])

            max_exp = float(avg_vals.max())
            max_theory = float(theory_vals.max()) if theory_vals.max() != 0 else 1.0
            scale = max_exp / max_theory
            theory_scaled = theory_vals * scale

            plt.figure(figsize=(7, 5))

            plt.plot(N_values, avg_vals,
                     marker="o", linestyle='-', label="Experimental Average",
                     color='darkgreen', linewidth=2)

            plt.plot(N_values, theory_scaled,
                     marker="s", linestyle="--",
                     label=f"Theoretical Complexity ({'O(N log N)' if 'Merge' in algo else 'O(N^2)'}) (Scaled)",
                     color='purple', linewidth=2)

            plt.xlabel("Input size (N)")
            plt.ylabel("Time (µs)")
            plt.title(f"{algo} — Experimental vs. Theoretical ({size} Inputs)")
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()

            filename = f"Theory_vs_Exp_{algo.replace(' ', '_')}_{size}.png"
            plt.savefig(filename)


    plt.show()


# ADDED FUNCTION


def plot_6_experiments_comparison():
    if not EXPERIMENT_RESULTS:
        print("No experiment results found to plot.")
        return

    cases = ["Best", "Avg", "Worst"]
    sizes = ["Small", "Large"]



    for case in cases:
        for size in sizes:

            merge_data = EXPERIMENT_RESULTS["Merge Sort"][size]
            insertion_data = EXPERIMENT_RESULTS["Insertion Sort"][size]

            if not merge_data["N"]:
                continue

            N_values = merge_data["N"]
            merge_times = merge_data[case]
            insertion_times = insertion_data[case]

            plt.figure(figsize=(8, 6))

            plt.plot(N_values, merge_times,
                     marker='o', linestyle='-', linewidth=2, markersize=8,
                     label='Merge Sort', color='#007acc')

            plt.plot(N_values, insertion_times,
                     marker='s', linestyle='-', linewidth=2, markersize=8,
                     label='Insertion Sort', color='#ff6347')

            for i, N in enumerate(N_values):
                plt.text(N, merge_times[i], f'{merge_times[i]:.0f}', ha='right', va='bottom', fontsize=8,
                         color='#007acc')
                plt.text(N, insertion_times[i], f'{insertion_times[i]:.0f}', ha='left', va='top', fontsize=8,
                         color='#ff6347')

            plt.xlabel("Input Size (N)")
            plt.ylabel("Execution Time (µs)")
            plt.title(f"{case} Case Comparison: Merge Sort vs Insertion Sort ({size} Inputs)")
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            plt.tight_layout()

            filename = f"comparison_{case}_{size}_Merge_vs_Insertion.png"
            plt.savefig(filename)


    plt.show()


# MAIN


def choose_dataset_size():
    print("COLOR CATEGORIZATION SYSTEM")
    print("================================\n")

    print("Select dataset size:")
    print(" 1. Small (500 images)")
    print(" 2. Medium (1500 images)")
    print(" 3. Large (3000 images)")
    print(" 4. Quick Test (80 images)\n")

    while True:
        choice = input("Enter choice (1-4): ").strip()
        if choice in DATASET_SIZES:
            return DATASET_SIZES[choice]
        print("Invalid choice.\n")


def main():
    if not os.path.isdir(DATASET_ROOT):
        print("\n\n---------------------------------------------------------")
        print(f" Dataset root folder not found: {DATASET_ROOT}")
        print("   Running experiments with dummy data only.")
        print("---------------------------------------------------------")
        run_experiments()

        plot_exp_vs_theory_original()

        plot_6_experiments_comparison()

        return

    run_experiments()

    plot_exp_vs_theory_original()

    plot_6_experiments_comparison()

    try:

        size_info = choose_dataset_size()

        image_paths = get_image_paths_for_size(size_info)
        total_images = len(image_paths)

        print("\n================ MERGE SORT ANALYSIS ================\n")
        start_merge_proc = time.perf_counter()
        stats_merge = analyze_with_merge_sort(image_paths)
        merge_processing_ms = (time.perf_counter() - start_merge_proc) * 1000
        print_color_results(stats_merge, total_images, "MERGE ", sort_algo="merge")

        print("\n================ K-MEANS ANALYSIS ===================\n")
        start_kmeans = time.perf_counter()
        stats_kmeans = analyze_with_kmeans(image_paths)
        kmeans_ms = (time.perf_counter() - start_kmeans) * 1000
        print_color_results(stats_kmeans, total_images, "K-MEANS ", sort_algo="merge")

        print("\n================ INSERTION SORT VIEW ================\n")

        print_color_results(
            stats_merge,
            total_images,
            "INSERTION SORT ",
            sort_algo="insertion",
        )

        items_for_sort = [
            (name, data)
            for name, data in stats_merge.items()
            if name != "Uncategorized" and data["count"] > 0
        ]

        items_for_sort = items_for_sort * 1000

        start_ms = time.perf_counter()
        merge_sort_color_stats(items_for_sort)
        merge_ms = (time.perf_counter() - start_ms) * 1000

        start_is = time.perf_counter()
        insertion_sort_color_stats(items_for_sort)
        insertion_ms = (time.perf_counter() - start_is) * 1000

        print("\nExecution Time Comparison (Sorting Same Color Stats):")
        print(f"Merge Sort    : {merge_ms:.4f} ms")
        print(f"Insertion Sort: {insertion_ms:.4f} ms\n")
        print(f"Image processing time for Merge (reference): {merge_processing_ms:.2f} ms")
        print(f"K-Means clustering time (reference)       : {kmeans_ms:.2f} ms\n")

        plot_time_comparison(merge_ms, insertion_ms)
        plot_difference_chart(merge_ms, insertion_ms)

    except RuntimeError as e:
        print(f"Error in image analysis: {e}.")


if __name__ == "__main__":
    main()