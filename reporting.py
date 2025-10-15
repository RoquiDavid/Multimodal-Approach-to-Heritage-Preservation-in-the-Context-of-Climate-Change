# reporting.py

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

#Visualisation
def plot_results_tiny(multimodal_results, ablation_results):
    print("\n" + "="*80)
    print("Graph generation...")
    print("="*80)

    #Figure 1: Architecture comparaison
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    models = list(multimodal_results.keys())
    accs = [multimodal_results[m]['weighted_ensemble']['accuracy'] for m in models]
    f1s = [multimodal_results[m]['weighted_ensemble']['f1'] for m in models]

    x = np.arange(len(models))

    #Subplot 1: Accuracy
    ax1 = axes[0]
    colors = ['#3498db', '#9b59b6', '#e74c3c', '#f39c12', '#2ecc71']
    bars1 = ax1.bar(x, accs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    for bar, acc in zip(bars1, accs):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax1.set_ylabel('Accuracy', fontweight='bold', fontsize=12)
    ax1.set_title('Model Comparison - Accuracy', fontweight='bold', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=15, ha='right')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_ylim(0, max(accs) + 0.1)

    #Subplot 2: F1-Score
    ax2 = axes[1]
    bars2 = ax2.bar(x, f1s, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    for bar, f1 in zip(bars2, f1s):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{f1:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

    ax2.set_ylabel('F1-Score', fontweight='bold', fontsize=12)
    ax2.set_title('Model Comparison - F1-Score', fontweight='bold', fontsize=14)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=15, ha='right')
    ax2.grid(axis='y', alpha=0.3)
    ax2.set_ylim(0, max(f1s) + 0.1)

    plt.tight_layout()
    plt.show()

    #Figure 2: Modality impact
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    #Subplot 1: Unimodal vs Multimodal
    ax1 = axes[0]

    configs = ['Sensor Only', 'Image Only', 'Best Multimodal']
    sensor_acc = ablation_results['SensorOnly']['accuracy']
    image_acc = ablation_results['ImageOnly']['accuracy']
    best_multi = max(multimodal_results.values(), key=lambda x: x['weighted_ensemble']['accuracy'])
    multi_acc = best_multi['weighted_ensemble']['accuracy']

    accs_modal = [sensor_acc, image_acc, multi_acc]
    cis = [ablation_results['SensorOnly']['accuracy_ci'],
           ablation_results['ImageOnly']['accuracy_ci'], 0]

    colors_modal = ['#e74c3c', '#3498db', '#2ecc71']
    bars = ax1.bar(configs, accs_modal, yerr=cis, capsize=10, color=colors_modal,
                   alpha=0.8, edgecolor='black', linewidth=2)

    for bar, acc in zip(bars, accs_modal):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.05,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=12)

    ax1.set_ylabel('Accuracy', fontweight='bold', fontsize=12)
    ax1.set_title('Impact of Multimodal Fusion', fontweight='bold', fontsize=14)
    ax1.set_ylim(0, max(accs_modal) + 0.15)
    ax1.grid(axis='y', alpha=0.3)

    #Subplot 2: Relative gains
    ax2 = axes[1]

    gain_vs_sensor = ((multi_acc - sensor_acc) / sensor_acc * 100) if sensor_acc > 0 else 0
    gain_vs_image = ((multi_acc - image_acc) / image_acc * 100) if image_acc > 0 else 0

    gains = [gain_vs_sensor, gain_vs_image]
    labels = ['vs Sensor Only', 'vs Image Only']
    colors_gain = ['#2ecc71' if g > 0 else '#e74c3c' for g in gains]

    bars = ax2.barh(labels, gains, color=colors_gain, alpha=0.8, edgecolor='black', linewidth=2)

    for bar, gain in zip(bars, gains):
        width = bar.get_width()
        sign = '+' if gain >= 0 else ''
        ax2.text(width + (2 if width > 0 else -2), bar.get_y() + bar.get_height()/2.,
                f'{sign}{gain:.1f}%', ha='left' if width > 0 else 'right',
                va='center', fontweight='bold', fontsize=12)

    ax2.set_xlabel('Relative Gain (%)', fontweight='bold', fontsize=12)
    ax2.set_title('Multimodal Fusion Gain', fontweight='bold', fontsize=14)
    ax2.axvline(x=0, color='black', linestyle='-', linewidth=1)
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.show()

    #Figure 3: Confusion Matrix
    best_model_name = max(multimodal_results.items(),
                         key=lambda x: x[1]['weighted_ensemble']['accuracy'])[0]
    best_result = multimodal_results[best_model_name]

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    cm = confusion_matrix(best_result['test_labels'],
                         best_result['weighted_ensemble']['predictions'],
                         labels=list(range(5)))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                square=True, cbar_kws={'label': 'Count'},
                linewidths=1, linecolor='gray')

    ax.set_title(f'Confusion Matrix - {best_model_name}', fontweight='bold', fontsize=14)
    ax.set_ylabel('True Label', fontweight='bold', fontsize=12)
    ax.set_xlabel('Predicted Label', fontweight='bold', fontsize=12)

    plt.tight_layout()
    plt.show()

#Results
def print_results_summary_tiny(multimodal_results, ablation_results):
    print("\n Multimodal comparaisons")
    print("-" * 100)
    print(f"{'Model':<25} {'Accuracy':>12} {'F1-Score':>12} {'Precision':>12} {'Recall':>12}")
    print("-" * 100)

    for model_name in sorted(multimodal_results.keys(),
                            key=lambda x: multimodal_results[x]['weighted_ensemble']['accuracy'],
                            reverse=True):
        res = multimodal_results[model_name]['weighted_ensemble']
        marker = "OK" if "Our_Approach" in model_name else ""
        print(f"{model_name:<25} {res['accuracy']:>12.4f} {res['f1']:>12.4f} "
              f"{res['precision']:>12.4f} {res['recall']:>12.4f}{marker}")

    print("-" * 100)

    print("\n Ablation study impact of modalities")
    print("-" * 100)
    print(f"{'Configuration':<25} {'Accuracy':>12} {'95% CI':>12} {'F1-Score':>12}")
    print("-" * 100)

    for model_name in sorted(ablation_results.keys()):
        res = ablation_results[model_name]
        print(f"{model_name:<25} {res['accuracy']:>12.4f} ±{res['accuracy_ci']:>10.4f} {res['f1']:>12.4f}")

    for model_name in sorted(multimodal_results.keys()):
        res = multimodal_results[model_name]['weighted_ensemble']
        print(f"{model_name + '_Multi':<25} {res['accuracy']:>12.4f} {'':>12} {res['f1']:>12.4f}")

    print("-" * 100)

    print("\n Multimodal fusion gains")
    print("-" * 100)

    sensor_acc = ablation_results['SensorOnly']['accuracy']
    image_acc = ablation_results['ImageOnly']['accuracy']

    best_model = max(multimodal_results.items(),
                    key=lambda x: x[1]['weighted_ensemble']['accuracy'])
    multi_acc = best_model[1]['weighted_ensemble']['accuracy']

    gain_sensor = ((multi_acc - sensor_acc) / sensor_acc * 100) if sensor_acc > 0 else 0
    gain_image = ((multi_acc - image_acc) / image_acc * 100) if image_acc > 0 else 0

    print(f"Best Multimodal vs Sensor Only: {gain_sensor:+.2f}%")
    print(f"Best Multimodal vs Image Only:  {gain_image:+.2f}%")
    print("-" * 100)

    print("\n Best model")
    print("-" * 100)
    print(f"Architecture: {best_model[0]}")
    print(f"Accuracy:     {best_model[1]['weighted_ensemble']['accuracy']:.4f}")
    print(f"F1-Score:     {best_model[1]['weighted_ensemble']['f1']:.4f}")
    print(f"Precision:    {best_model[1]['weighted_ensemble']['precision']:.4f}")
    print(f"Recall:       {best_model[1]['weighted_ensemble']['recall']:.4f}")
    print("-" * 100)

def plot_correlation_study_results(study_results):
    print("\n" + "="*80)
    print("Correlation study")
    print("="*80)

    correlations = list(study_results.keys())
    accuracies = [res['accuracy'] for res in study_results.values()]
    f1_scores = [res['f1'] for res in study_results.values()]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(correlations, accuracies, 'o-', label='Accuracy', color='#3498db', linewidth=2, markersize=8)
    ax.plot(correlations, f1_scores, 's--', label='F1-Score (Weighted)', color='#2ecc71', linewidth=2, markersize=8)

    # Get the best value
    best_tc = max(study_results, key=lambda k: study_results[k]['accuracy'])
    best_acc = study_results[best_tc]['accuracy']
    ax.annotate(f'Meilleur ({best_acc:.3f})',
                xy=(best_tc, best_acc),
                xytext=(best_tc, best_acc + 0.02),
                arrowprops=dict(facecolor='black', shrink=0.05),
                ha='center', fontweight='bold')

    ax.set_xlabel('Target Correlation', fontweight='bold', fontsize=12)
    ax.set_ylabel('Performance', fontweight='bold', fontsize=12)
    ax.set_title('Impact de la Corrélation Cible sur la Performance du Modèle', fontweight='bold', fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax.legend()
    ax.set_ylim(bottom=min(accuracies + f1_scores) - 0.05, top=max(accuracies + f1_scores) + 0.05)

    plt.tight_layout()
    plt.show()

    return best_tc
