import subprocess
import json
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List

def run_perf_analyzer(
    model_name: str,
    batch_sizes: List[int],
    concurrencies: List[int],
    shape: str = "images:3,640,640"
) -> Dict:
    """
    Run perf_analyzer with different parameters
    """
    results = {}
    
    for batch_size in batch_sizes:
        for concurrency in concurrencies:
            cmd = [
                "perf_analyzer",
                "-m", model_name,
                "-u", "localhost:8000",
                "-b", str(batch_size),
                "--concurrency-range", f"{concurrency}:{concurrency}:1",
                "--shape", shape,
                "--input-data", "zero",
                "--measurement-interval", "10000",
                "-f", f"results_{model_name}_b{batch_size}_c{concurrency}.json"
            ]
            
            print(f"Running: {' '.join(cmd)}")
            
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                
                # Parse results
                with open(f"results_{model_name}_b{batch_size}_c{concurrency}.json", 'r') as f:
                    result = json.load(f)
                    results[(model_name, batch_size, concurrency)] = result
                    
            except subprocess.CalledProcessError as e:
                print(f"Error running perf_analyzer: {e}")
    
    return results

def analyze_results(results: Dict) -> pd.DataFrame:
    """
    Analyze and summarize performance results
    """
    data = []
    
    for (model_name, batch_size, concurrency), result in results.items():
        throughput = result.get('throughput', 0)
        latency = result.get('latency', {})
        
        data.append({
            'model': model_name,
            'batch_size': batch_size,
            'concurrency': concurrency,
            'throughput_infer/sec': throughput,
            'latency_avg_ms': latency.get('avg', 0) * 1000,
            'latency_p95_ms': latency.get('p95', 0) * 1000,
            'latency_p99_ms': latency.get('p99', 0) * 1000
        })
    
    return pd.DataFrame(data)

def plot_results(df: pd.DataFrame):
    """
    Plot performance results
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Throughput vs Batch Size
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        axes[0, 0].plot(model_data['batch_size'], model_data['throughput_infer/sec'], 
                       marker='o', label=model)
    axes[0, 0].set_xlabel('Batch Size')
    axes[0, 0].set_ylabel('Throughput (infer/sec)')
    axes[0, 0].set_title('Throughput vs Batch Size')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Latency vs Batch Size
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        axes[0, 1].plot(model_data['batch_size'], model_data['latency_avg_ms'], 
                       marker='o', label=model)
    axes[0, 1].set_xlabel('Batch Size')
    axes[0, 1].set_ylabel('Average Latency (ms)')
    axes[0, 1].set_title('Latency vs Batch Size')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Throughput vs Concurrency
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        axes[1, 0].plot(model_data['concurrency'], model_data['throughput_infer/sec'], 
                       marker='o', label=model)
    axes[1, 0].set_xlabel('Concurrency')
    axes[1, 0].set_ylabel('Throughput (infer/sec)')
    axes[1, 0].set_title('Throughput vs Concurrency')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Latency vs Concurrency
    for model in df['model'].unique():
        model_data = df[df['model'] == model]
        axes[1, 1].plot(model_data['concurrency'], model_data['latency_avg_ms'], 
                       marker='o', label=model)
    axes[1, 1].set_xlabel('Concurrency')
    axes[1, 1].set_ylabel('Average Latency (ms)')
    axes[1, 1].set_title('Latency vs Concurrency')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig('performance_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def find_optimal_parameters(df: pd.DataFrame, max_latency_ms: float = 1000):
    """
    Find optimal parameters for different scenarios
    """
    results = {}
    
    # Mode 1: Minimum latency (< max_latency_ms)
    min_latency_df = df[df['latency_avg_ms'] < max_latency_ms]
    if not min_latency_df.empty:
        min_latency = min_latency_df.loc[min_latency_df['latency_avg_ms'].idxmin()]
        results['min_latency'] = {
            'model': min_latency['model'],
            'batch_size': int(min_latency['batch_size']),
            'concurrency': int(min_latency['concurrency']),
            'latency_ms': float(min_latency['latency_avg_ms']),
            'throughput': float(min_latency['throughput_infer/sec'])
        }
    
    # Mode 2: Maximum throughput with latency constraint
    constrained_df = df[df['latency_avg_ms'] < max_latency_ms]
    if not constrained_df.empty:
        max_throughput = constrained_df.loc[constrained_df['throughput_infer/sec'].idxmax()]
        results['max_throughput'] = {
            'model': max_throughput['model'],
            'batch_size': int(max_throughput['batch_size']),
            'concurrency': int(max_throughput['concurrency']),
            'latency_ms': float(max_throughput['latency_avg_ms']),
            'throughput': float(max_throughput['throughput_infer/sec'])
        }
    
    return results

# Main execution
if __name__ == "__main__":
    # Test different models
    models = ["yolo_det", "yolo_seg", "yolo_ensemble"]
    batch_sizes = [1, 2, 4, 8, 16]
    concurrencies = [1, 2, 4, 8]
    
    all_results = {}
    
    for model in models:
        results = run_perf_analyzer(model, batch_sizes, concurrencies)
        all_results.update(results)
    
    # Analyze results
    df = analyze_results(all_results)
    print("\nPerformance Results:")
    print(df.to_string())
    
    # Save to CSV
    df.to_csv('performance_analysis.csv', index=False)
    
    # Plot results
    plot_results(df)
    
    # Find optimal parameters
    optimal = find_optimal_parameters(df, max_latency_ms=1000)  # 1 second
    
    print("\nOptimal Parameters:")
    for mode, params in optimal.items():
        print(f"\n{mode}:")
        for key, value in params.items():
            print(f"  {key}: {value}")